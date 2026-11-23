"""Beaver CLI.

``beaver --data-train ... --network-config ...``  weaver's command line, unchanged (beaver.train)
``beaver train|predict|export config.yaml``      beaver's YAML mode
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

USAGE = """
beaver YAML mode:
    beaver train <config.yaml>        Train
    beaver predict <config.yaml>      Evaluate best checkpoint on test_path, write predictions
    beaver export <config.yaml>       Export best checkpoint to ONNX

Every other invocation takes weaver's arguments (beaver --help lists them), e.g.
    beaver --data-train 'data/*.parquet' --data-config data.yaml --network-config net.py ...
"""

YAML_COMMANDS = ("train", "predict", "export")


def _is_yaml_mode(argv: list[str]) -> bool:
    if len(argv) == 1 and argv[0].endswith((".yaml", ".yml")):
        return True
    return len(argv) >= 1 and argv[0] in YAML_COMMANDS


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-v", "--version", "version"):
        from beaver import __version__

        print(f"beaver {__version__}")
        return 0
    if argv and argv[0] == "yaml-help":
        print(USAGE)
        return 0
    if not _is_yaml_mode(argv):
        # weaver mode: same arguments and behaviour as the `weaver` command
        from beaver import train as weaver_mode

        sys.argv = [sys.argv[0], *argv]
        weaver_mode.main()
        return 0
    command, rest = (argv[0], argv[1:]) if argv[0] in YAML_COMMANDS else ("train", argv)
    if not rest:
        print(f"Error: {command} requires a config file")
        return 1
    config_path = Path(rest[0])
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        return 1
    return {"train": run_train, "predict": run_predict, "export": run_export}[command](config_path)


def _setup(config_path: Path, for_inference: bool = False):
    from beaver.config import ConfigLoader
    from beaver.models import get_model, resolve_inputs

    config = ConfigLoader.from_yaml(config_path)
    data_config = config.resolved_data()
    model_cfg = config.model
    if for_inference:
        model_cfg = model_cfg.model_copy(
            update={"params": {**model_cfg.params, "for_inference": True}}
        )
    model = get_model(model_cfg, data_config)
    input_map = resolve_inputs(config.model, data_config.input_names)
    return config, data_config, model, input_map


def _datasets(config, data_config):
    from beaver.data import BeaverDataset

    t, paths = config.train, config.data_paths
    common = dict(
        batch_size=t.batch_size,
        fetch_step=t.fetch_step,
        fetch_by_files=t.fetch_by_files,
        backend=t.backend,
        in_memory=t.in_memory,
        seed=t.seed or 0,
    )
    train_range, val_range, val_files = (0.0, 1.0), (0.0, 1.0), paths.get("val")
    if not val_files and t.train_val_split:
        train_range, val_range, val_files = (
            (0.0, t.train_val_split),
            (t.train_val_split, 1.0),
            paths["train"],
        )
    train = BeaverDataset(
        data_config, paths["train"], for_training=True, load_range=train_range, **common
    )
    val = None
    if val_files:
        val = BeaverDataset(
            data_config,
            val_files,
            for_training=True,
            shuffle=False,
            drop_last=False,
            load_range=val_range,
            **common,
        )
    return train, val


def run_train(config_path: Path) -> int:
    from beaver.distributed.context import DistributedContext
    from beaver.tracking import get_tracker
    from beaver.training import Trainer

    ctx = DistributedContext.from_env()
    config, data_config, model, input_map = _setup(config_path)
    if not config.data_paths.get("train"):
        print("Error: data.train_path not set")
        return 1

    tracker = get_tracker(config.tracking) if ctx.is_main else None
    if tracker is not None:
        tracker.init(
            project=config.tracking.project,
            name=config.tracking.experiment or config_path.stem,
            tags=config.tracking.tags,
        )

    out = Path(config.train.checkpoint_dir)
    if ctx.is_main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(config_path.read_text())
        (out / "data_config.resolved.json").write_text(data_config.model_dump_json(indent=2))
        print(f"Model: {config.model.name} | inputs: {input_map}")

    train_ds, val_ds = _datasets(config, data_config)
    trainer = Trainer(
        model, config.train, input_map, data_config.class_names, tracker=tracker, ctx=ctx
    )
    trainer.fit(train_ds, val_ds)
    ctx.cleanup()
    return 0


def run_predict(config_path: Path) -> int:
    import numpy as np

    from beaver.data import BeaverDataset
    from beaver.distributed.context import DistributedContext
    from beaver.training import Trainer

    ctx = DistributedContext.from_env()
    config, data_config, model, input_map = _setup(config_path)
    test_path = config.data_paths.get("test")
    if not test_path:
        print("Error: data.test_path not set")
        return 1
    t = config.train
    trainer = Trainer(
        model, t.model_copy(update={"resume": False}), input_map, data_config.class_names, ctx=ctx
    )
    trainer.ckpt.load(trainer.model, checkpoint="best", device=trainer.device)
    ds = BeaverDataset(
        data_config,
        test_path,
        batch_size=t.batch_size,
        for_training=False,
        shuffle=False,
        drop_last=False,
        fetch_step=t.fetch_step,
        backend=t.backend,
    )
    loss, metrics, preds = trainer.evaluate(ds)
    if ctx.is_main:
        import awkward as ak

        out = Path(
            config.raw.get("data", {}).get("predict_output")
            or Path(t.checkpoint_dir) / "predict.parquet"
        )
        cols = {
            f"score_{c}": np.ascontiguousarray(preds["probs"][:, i])
            for i, c in enumerate(data_config.class_names)
        }
        cols["label"] = preds["label"]
        cols.update({k: np.asarray(v) for k, v in preds["observers"].items()})
        ak.to_parquet(ak.zip(cols, depth_limit=1), out)
        metrics["loss"] = loss
        (out.with_suffix(".metrics.json")).write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))
        print(f"Predictions written to {out}")
    ctx.cleanup()
    return 0


def run_export(config_path: Path) -> int:
    from beaver.export import OnnxExporter
    from beaver.training.checkpoint import CheckpointManager

    config, data_config, model, input_map = _setup(config_path, for_inference=True)
    CheckpointManager(config.train.checkpoint_dir).load(model, checkpoint="best")
    out = Path(config.train.checkpoint_dir) / "model.onnx"
    OnnxExporter(model, data_config, input_map).export(out)
    print(f"Exported {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
