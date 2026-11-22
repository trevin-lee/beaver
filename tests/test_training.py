"""Optimizers, schedules, metrics, and an end-to-end train/resume/predict/export run."""

import math

import numpy as np
import pytest
import torch
import yaml

from beaver.training.metrics import classification_metrics, rejection_at, roc_auc
from beaver.training.optim import Lookahead, create_optimizer, param_groups
from beaver.training.scheduler import lr_factor


def test_roc_auc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.normal(size=500) + y * 0.8
    s[::10] = 0.0  # ties
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :]))
    assert roc_auc(y, s) == pytest.approx(brute, abs=1e-12)


def test_rejection_and_metrics():
    sig, bkg = np.linspace(0.5, 1, 1000), np.linspace(0, 0.9, 1000)
    assert rejection_at(sig, bkg, 0.5) == pytest.approx(1 / np.mean(bkg >= np.quantile(sig, 0.5)))
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    m = classification_metrics(np.array([0, 1, 0, 1]), probs, ["QCD", "Top"])
    assert m["accuracy"] == 1.0 and m["auc"] == 1.0 and "rej50/Top" in m


def test_flat_decay_schedule_matches_weaver():
    spe, epochs = 100, 20
    assert lr_factor("flat+decay", 0, spe, epochs) == 1.0
    assert lr_factor("flat+decay", 14 * spe - 1, spe, epochs) == 1.0
    assert lr_factor("flat+decay", 20 * spe, spe, epochs) == pytest.approx(0.01)
    assert lr_factor("flat+decay", 17 * spe, spe, epochs) == pytest.approx(0.01**0.5)
    assert lr_factor("cosine", 0, spe, epochs, warmup_steps=10) == pytest.approx(0.1)


def test_ranger_lookahead_and_state_roundtrip():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 1))
    opt = create_optimizer(model, "ranger", 1e-2, 0.01)
    assert isinstance(opt, Lookahead)
    x, y = torch.randn(64, 4), torch.randn(64, 1)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    state = opt.state_dict()
    opt2 = create_optimizer(model, "ranger", 1e-2, 0.01)
    opt2.load_state_dict(state)
    assert opt2._step == 30 and len(state["slow"]) == len(list(model.parameters()))


def test_no_decay_groups():
    from beaver.models import ParticleTransformer

    m = ParticleTransformer(
        input_dim=3,
        num_classes=2,
        embed_dims=[8],
        pair_embed_dims=None,
        num_heads=2,
        num_layers=1,
        num_cls_layers=1,
    )
    decay, no_decay = param_groups(m, 0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert any(p is m.cls_token for p in no_decay["params"])
    assert all(p.ndim > 1 for p in decay["params"])


@pytest.fixture()
def run_config(tmp_path, toy_files, examples_dir):
    cfg = {
        "train": {
            "epochs": 2,
            "batch_size": 64,
            "learning_rate": 3e-3,
            "samples_per_epoch": 1280,
            "num_workers": 0,
            "fetch_step": 0.25,
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "seed": 1,
            "scheduler": "flat+decay",
            "log_every": 5,
        },
        "data": {
            "config": str(examples_dir / "top_landscape" / "data.yaml"),
            "train_path": toy_files["train"],
            "val_path": toy_files["val"],
            "test_path": toy_files["val"],
            "predict_output": str(tmp_path / "pred.parquet"),
        },
        "model": {
            "name": "particle_transformer",
            "params": {
                "embed_dims": [32, 32],
                "pair_embed_dims": [16, 16],
                "num_heads": 4,
                "num_layers": 2,
                "num_cls_layers": 1,
            },
        },
        "tracking": {"backend": "none"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, tmp_path


def test_threaded_loader_training(run_config):
    from beaver.cli import main

    path, tmp = run_config
    cfg = yaml.safe_load(path.read_text())
    cfg["train"].update(
        {"loader": "threads", "epochs": 1, "checkpoint_dir": str(tmp / "ckpt_threads")}
    )
    path.write_text(yaml.safe_dump(cfg))
    assert main(["train", str(path)]) == 0
    assert torch.load(tmp / "ckpt_threads" / "last.pt", weights_only=False)["global_step"] == 20


def test_end_to_end_train_resume_predict_export(run_config):
    import awkward as ak

    from beaver.cli import main

    path, tmp = run_config
    assert main(["train", str(path)]) == 0
    ckpt = torch.load(tmp / "ckpt" / "last.pt", weights_only=False)
    assert ckpt["epoch"] == 1 and ckpt["global_step"] == 2 * 20
    assert (tmp / "ckpt" / "best.pt").exists()

    # resume: bump epochs, training continues from epoch 2 with the same step counter
    cfg = yaml.safe_load(path.read_text())
    cfg["train"]["epochs"] = 3
    path.write_text(yaml.safe_dump(cfg))
    assert main(["train", str(path)]) == 0
    ckpt = torch.load(tmp / "ckpt" / "last.pt", weights_only=False)
    assert ckpt["epoch"] == 2 and ckpt["global_step"] == 3 * 20

    assert main(["predict", str(path)]) == 0
    pred = ak.from_parquet(tmp / "pred.parquet")
    assert set(pred.fields) >= {"score_QCD", "score_Top", "label", "jet_pt", "jet_eta"}
    assert len(pred) == 600
    acc = np.mean(np.argmax(np.stack([pred.score_QCD, pred.score_Top], 1), 1) == pred.label)
    assert acc > 0.8, acc  # toy classes are easy to separate

    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    assert main(["export", str(path)]) == 0
    sess = ort.InferenceSession(str(tmp / "ckpt" / "model.onnx"))
    assert [i.name for i in sess.get_inputs()] == ["pf_features", "pf_vectors", "pf_mask"]


def test_onnx_matches_torch(top_data_config, tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from beaver.export import OnnxExporter
    from beaver.models import ParticleTransformer

    torch.manual_seed(0)
    model = ParticleTransformer(
        input_dim=7,
        num_classes=2,
        embed_dims=[16, 16],
        pair_embed_dims=[8],
        num_heads=2,
        num_layers=1,
        num_cls_layers=1,
        for_inference=True,
    ).eval()
    imap = {"x": "pf_features", "v": "pf_vectors", "mask": "pf_mask"}
    exp = OnnxExporter(model, top_data_config, imap)
    out = exp.export(tmp_path / "m.onnx")
    sess = ort.InferenceSession(str(out))
    for length in (128, 40):  # dynamic sequence length
        xs = exp.dummy_inputs(batch_size=3, length=length)
        ref = model(*xs).detach().numpy()
        got = sess.run(None, dict(zip(imap.values(), [t.numpy() for t in xs])))[0]
        np.testing.assert_allclose(got, ref, atol=1e-4)
        assert math.isclose(float(got.sum()), 3.0, rel_tol=1e-4)
