"""Reader, preprocessing and dataset behaviour on toy TopLandscape-like files."""

import awkward as ak
import numpy as np
import pytest
import torch

from beaver.config.data_config import DataConfig
from beaver.data import BeaverDataset, FileReader, auto_standardize, finalize, shard_units
from beaver.data.kernels import available_backends


def test_reader_partial_reads_match_full_read(toy_files):
    r = FileReader()
    f = toy_files["train"][0]
    full = r.read(f, ["part_px", "jet_label"])
    for a, b in [(0, 100), (37, 412), (950, 1200), (1199, 1500)]:
        part = r.read(f, ["part_px", "jet_label"], a, b)
        assert ak.to_list(part["part_px"]) == ak.to_list(full["part_px"][a:b])
    assert r.get_num_entries(f) == 1200


def test_load_branches_resolve_new_variables(top_data_config):
    assert top_data_config.get_load_branches() == {
        "part_px",
        "part_py",
        "part_pz",
        "part_energy",
        "jet_label",
    }
    # observers jet_pt/jet_eta are derived from constituents, so nothing extra is read
    assert (
        top_data_config.get_load_branches(for_training=False) == top_data_config.get_load_branches()
    )
    cfg = top_data_config.model_copy(update={"observers": ["jet_pt", "src_row"]})
    assert "src_row" in cfg.get_load_branches(for_training=False)


@pytest.mark.parametrize("backend", available_backends())
def test_finalize_shapes_and_values(toy_files, top_data_config, backend):
    r = FileReader()
    table = r.read(toy_files["train"][0], sorted(top_data_config.get_load_branches()), 0, 300)
    out = finalize(table, top_data_config, backend=backend)
    assert out["inputs"]["pf_features"].shape == (300, 7, 128)
    assert out["inputs"]["pf_vectors"].shape == (300, 4, 128)
    assert out["inputs"]["pf_mask"].shape == (300, 1, 128)
    np.testing.assert_array_equal(out["label"], ak.to_numpy(table["jet_label"]))
    counts = ak.to_numpy(ak.num(table["part_px"]))
    np.testing.assert_array_equal(out["inputs"]["pf_mask"][:, 0].sum(1), np.minimum(counts, 128))
    # wrap padding repeats the real particles; mask stays constant-padded with 0
    i = int(np.argmin(counts))
    n = counts[i]
    np.testing.assert_array_equal(
        out["inputs"]["pf_vectors"][i, :, n : 2 * n], out["inputs"]["pf_vectors"][i, :, :n]
    )
    assert np.isfinite(out["inputs"]["pf_features"]).all()
    # sum of constituent 4-vectors -> jet pt observer only in inference mode
    assert out["observers"] == {}


def test_selection_and_observers(toy_files, top_data_config):
    cfg = top_data_config.model_copy(update={"test_time_selection": "jet_pt > 400"})
    table = FileReader().read(toy_files["val"][0], sorted(cfg.get_load_branches(False)))
    out = finalize(table, cfg, for_training=False)
    assert (out["observers"]["jet_pt"] > 400).all()
    assert len(out["label"]) == len(out["observers"]["jet_pt"]) < len(table["jet_label"])


def test_auto_standardization(toy_files):
    cfg = DataConfig.from_weaver_dict(
        {
            "preprocess": {"method": "auto"},
            "new_variables": {"part_pt": "np.hypot(part_px, part_py)"},
            "inputs": {"x": {"length": 16, "vars": ["part_pt", ["part_energy", None]]}},
            "labels": {"type": "index", "value": "jet_label", "names": ["a", "b"]},
        }
    )
    assert cfg.needs_auto_standardization
    table = FileReader().read(toy_files["train"][0], sorted(cfg.get_load_branches()))
    resolved = auto_standardize(cfg, table)
    v = resolved.inputs["x"].variables
    pt = ak.to_numpy(ak.flatten(np.hypot(table["part_px"], table["part_py"])))
    assert v[0].center == pytest.approx(np.median(pt), rel=1e-6)
    assert v[1].center is None
    out = finalize(table, resolved)["inputs"]["x"][:, 0]
    assert abs(np.median(out[out != 0])) < 0.2


@pytest.mark.parametrize("nfiles,num_shards", [(3, 2), (3, 7), (1, 4), (5, 5)])
def test_sharding_covers_every_event_exactly_once(nfiles, num_shards):
    files = [f"f{i}" for i in range(nfiles)]
    n = 1000
    seen = np.zeros((nfiles, n), int)
    for s in range(num_shards):
        for u in shard_units(files, (0.0, 1.0), s, num_shards):
            a, b = round(u.start * n), round(u.end * n)
            seen[int(u.path[1:]), a:b] += 1
    assert (seen == 1).all()


def test_dataset_finite_pass_yields_every_event_once(toy_files, top_data_config):
    ds = BeaverDataset(
        top_data_config,
        toy_files["train"],
        batch_size=128,
        for_training=True,
        shuffle=True,
        drop_last=False,
        fetch_step=0.1,
    )
    labels, sizes = [], []
    for inputs, label, _ in ds:
        assert set(inputs) == {"pf_points", "pf_features", "pf_vectors", "pf_mask"}
        assert inputs["pf_features"].dtype == torch.float32
        labels.append(label)
        sizes.append(len(label))
    assert sum(sizes) == 3 * 1200 and all(s == 128 for s in sizes[:-1])
    expected = np.concatenate(
        [ak.to_numpy(FileReader().read(f, ["jet_label"])["jet_label"]) for f in toy_files["train"]]
    )
    assert np.bincount(torch.cat(labels).numpy()).tolist() == np.bincount(expected).tolist()


def test_batches_mix_files(toy_files, top_data_config):
    ds = BeaverDataset(top_data_config, toy_files["train"], batch_size=256, fetch_step=0.1, seed=1)
    _, label, _ = next(iter(ds))
    assert 0.2 < label.float().mean() < 0.8


def test_infinite_and_in_memory(toy_files, top_data_config):
    ds = BeaverDataset(
        top_data_config,
        toy_files["val"],
        batch_size=200,
        infinite=True,
        in_memory=True,
        fetch_step=0.5,
    )
    it = iter(ds)
    batches = [next(it) for _ in range(10)]  # 600 events -> 3 per pass, keeps going
    assert all(len(b[1]) == 200 for b in batches)
    assert len(ds._cache) == 2


def test_dataloader_workers_partition_data(toy_files, top_data_config):
    ds = BeaverDataset(
        top_data_config, toy_files["train"], batch_size=100, drop_last=False, shuffle=False
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=2)
    total = sum(len(lbl) for _, lbl, _ in loader)
    assert total == 3 * 1200


def test_threaded_loader_yields_same_events(toy_files, top_data_config):
    from beaver.data import ThreadedLoader

    ds = BeaverDataset(
        top_data_config, toy_files["train"], batch_size=100, drop_last=False, shuffle=False
    )
    plain = torch.cat([lbl for _, lbl, _ in ds])
    threaded = torch.cat([lbl for _, lbl, _ in ThreadedLoader(ds, prefetch=2)])
    assert torch.equal(plain, threaded)


def test_threaded_loader_propagates_errors_and_stops_early():
    from beaver.data import ThreadedLoader

    def boom():
        yield 1
        raise RuntimeError("producer failed")

    it = iter(ThreadedLoader(boom()))
    assert next(it) == 1
    with pytest.raises(RuntimeError, match="producer failed"):
        next(it)

    def endless():
        i = 0
        while True:
            yield i
            i += 1

    gen = iter(ThreadedLoader(endless(), prefetch=2))
    assert [next(gen) for _ in range(5)] == [0, 1, 2, 3, 4]
    gen.close()  # consumer stops early -> producer thread exits
