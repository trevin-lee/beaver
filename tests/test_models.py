"""YAML-mode model registry on top of the weaver models: shapes, padding invariance, trimming, binding."""

import pytest
import torch

from beaver.config.model_config import ModelConfig
from beaver.models import ParticleNet, ParticleTransformer, get_model, resolve_inputs
from beaver.models.particle_transformer import SequenceTrimmer


def toy_batch(n=6, p=20, c=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    counts = torch.randint(3, p, (n,), generator=g)
    mask = (torch.arange(p)[None, :] < counts[:, None]).float().unsqueeze(1)
    x = torch.randn(n, c, p, generator=g) * mask
    pt = torch.rand(n, 1, p, generator=g) * 50 + 1
    eta, phi = torch.randn(n, 1, p, generator=g) * 0.2, torch.randn(n, 1, p, generator=g) * 0.2
    v = torch.cat([pt * phi.cos(), pt * phi.sin(), pt * eta.sinh(), pt * eta.cosh()], 1) * mask
    return x, v, mask


def small_part(**kw):
    cfg = dict(
        input_dim=7,
        num_classes=3,
        embed_dims=[32, 64, 32],
        pair_embed_dims=[16, 16],
        num_heads=4,
        num_layers=2,
        num_cls_layers=1,
    )
    cfg.update(kw)
    return ParticleTransformer(**cfg)


def test_part_output_shape_and_cls_token_sees_particles():
    torch.manual_seed(0)
    model = small_part(trim=False).eval()
    x, v, mask = toy_batch()
    out = model(x, v=v, mask=mask)
    assert out.shape == (6, 3)
    # change one feature of the first (real) particle -> output must change. A uniform shift of all
    # features of a particle would be removed exactly by the embedding's LayerNorm, so perturb one.
    x2 = x.clone()
    x2[:, 0, 0] += 5.0
    assert (model(x2, v=v, mask=mask) - out).abs().max() > 1e-3


@pytest.mark.parametrize("sparse", [True, False])
def test_part_is_invariant_to_extra_padding(sparse):
    torch.manual_seed(0)
    model = small_part(trim=False, pair_embed_sparse_eval=(sparse, sparse)).eval()
    x, v, mask = toy_batch()
    pad = lambda t: torch.cat([t, torch.full_like(t[..., :9], 3.0)], -1)  # noqa: E731
    out = model(x, v=v, mask=mask)
    out_padded = model(
        pad(x), v=pad(v), mask=torch.cat([mask, torch.zeros_like(mask[..., :9])], -1)
    )
    torch.testing.assert_close(out, out_padded, atol=1e-5, rtol=1e-5)


def test_sparse_and_dense_pair_embedding_agree_in_eval():
    torch.manual_seed(0)
    dense = small_part(trim=False, pair_embed_sparse_eval=(False, False)).eval()
    sparse = small_part(trim=False, pair_embed_sparse_eval=(True, True)).eval()
    sparse.load_state_dict(dense.state_dict())
    x, v, mask = toy_batch()
    torch.testing.assert_close(
        dense(x, v=v, mask=mask), sparse(x, v=v, mask=mask), atol=1e-5, rtol=1e-5
    )


def test_part_without_pair_features_and_backward():
    model = small_part(pair_embed_dims=None)
    x, v, mask = toy_batch()
    out = model(x, v=v, mask=mask)
    out.sum().backward()
    assert model.cls_token.grad is not None and model.cls_token.grad.abs().sum() > 0


def test_trimmer_eval_keeps_all_particles_and_trims_padding():
    t = SequenceTrimmer(enabled=True, warmup_steps=0).eval()
    x, v, mask = toy_batch(p=30)
    x2, v2, m2, _ = t(x, v, mask)
    assert m2.shape[-1] == int(mask.sum(-1).max())
    torch.testing.assert_close(m2.sum(-1).float(), mask.sum(-1))


def test_trimmer_train_drops_at_most_tail_particles():
    torch.manual_seed(0)
    t = SequenceTrimmer(enabled=True, warmup_steps=0).train()
    x, v, mask = toy_batch(n=64, p=40)
    x2, v2, m2, _ = t(x, v, mask)
    assert m2.shape[-1] <= 40
    assert (m2.sum(-1) <= mask.sum(-1)).all()


def test_particlenet_shapes_and_padding_invariance():
    torch.manual_seed(0)
    model = ParticleNet(
        input_dim=7,
        num_classes=2,
        conv_params=[(4, (16, 16)), (4, (32, 32))],
        fc_params=[(32, 0.0)],
        trim=False,
    ).eval()
    x, v, mask = toy_batch()
    pts = v[:, :2] / 50
    out = model(pts, x, mask=mask)
    assert out.shape == (6, 2)
    pad = lambda t: torch.cat([t, torch.full_like(t[..., :5], 0.5)], -1)  # noqa: E731
    out2 = model(pad(pts), pad(x), mask=torch.cat([mask, torch.zeros_like(mask[..., :5])], -1))
    torch.testing.assert_close(out, out2, atol=1e-5, rtol=1e-5)


def test_get_model_infers_dims_and_binds_inputs(top_data_config):
    cfg = ModelConfig(
        name="particle_transformer",
        params={"num_layers": 1, "num_cls_layers": 1, "embed_dims": [16], "pair_embed_dims": [8]},
    )
    model = get_model(cfg, top_data_config)
    assert model.embed.input_bn.num_features == 7 and model.fc[-1].out_features == 2
    assert resolve_inputs(cfg, top_data_config.input_names) == {
        "x": "pf_features",
        "v": "pf_vectors",
        "mask": "pf_mask",
    }
    pnet = get_model(ModelConfig(name="particle_net"), top_data_config)
    assert pnet.bn_fts.num_features == 7


def test_missing_optional_group_is_dropped(top_data_config):
    cfg = ModelConfig(name="particle_transformer")
    groups = [g for g in top_data_config.input_names if g != "pf_vectors"]
    assert "v" not in resolve_inputs(cfg, groups)
    with pytest.raises(ValueError):
        resolve_inputs(cfg, ["pf_vectors"])
