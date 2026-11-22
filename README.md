# Beaver

**Better Weaver**: a compact training framework for jet tagging and other particle-physics ML. It is configured only with YAML, reads [weaver](https://github.com/hqucms/weaver-core) data configs as they are, supports DDP, and optionally runs its data-loading hot path in parallel Rust kernels.

- **Models:** Particle Transformer (v1) and ParticleNet, ported from weaver-core. Register your own with `@register_model`.
- **Data:** ROOT, Parquet or HDF5 input. Weaver data YAML: `new_variables`, `selection`, padding with `wrap` or `constant`, manual or `auto` standardization, and `simple`/`index`/`custom` labels.
- **Pipeline:**
  - Data is sharded across DDP ranks and DataLoader workers.
  - Each fetch reads part of every file, so batches mix files.
  - Parquet reads load only the row groups that cover the requested range.
  - The dataset yields whole batches.
  - Infinite (steps-per-epoch) and in-memory modes are available.
- **Training:**
  - Optimizers: Ranger (RAdam + Lookahead), AdamW, and others.
  - Schedules: flat+decay, cosine, and others, applied per step.
  - Precision: bf16 or fp16 autocast.
  - Checkpoints are resumable and include optimizer, scheduler and RNG state.
  - Metrics: accuracy, AUC, and ParT-style background rejection.
- **Outputs:** predictions to Parquet, and ONNX export using weaver's input conventions.

## Install

```bash
pip install -e ".[dev]"          # pure Python
pip install ./native             # optional: Rust kernels (needs a Rust toolchain)
```

`BEAVER_BACKEND=auto|rust|python` chooses the kernel backend. The default, `auto`, uses Rust when it is installed. Both backends produce identical results, and the test suite checks this.

## Usage

```bash
beaver train examples/top_landscape/part.yaml
torchrun --nproc_per_node=4 -m beaver.cli train examples/jetclass/part.yaml
beaver predict examples/top_landscape/part.yaml   # writes scores + observers to parquet
beaver export  examples/top_landscape/part.yaml   # ONNX + preprocessing JSON
```

A config file has four sections: `train` (see `TrainConfig`), `data` (a weaver data YAML plus `train_path`/`val_path`/`test_path` globs), `model` (`name`, `params`, and optional `inputs` mapping forward arguments to data groups), and `tracking` (ClearML, MLflow or none). Training resumes from `checkpoint_dir/last.pt` when that file exists.

## Performance

Each data fetch reads the files, builds the derived variables, and then runs one fused step on each input group: standardize, clip, pad, replace NaN/inf, stack, and shuffle. The Rust backend (`native/`, built with PyO3 and rayon) runs that last step in parallel over jets. It writes every jet directly to its shuffled position, so the padded arrays are never copied a second time.

`python benchmarks/bench_pipeline.py` measures one process on 200k JetClass-shaped jets (four input groups, 24 variables × 128 particles) on an Apple M-series CPU:

| stage | python | rust |
|---|---|---|
| standardize/pad/stack + shuffle | 1951 ms | 155 ms (12.6×) |
| full fetch (read, new variables, kernels) | 2340 ms | 532 ms (4.4×) |
| throughput per loader process | 85k jets/s | 376k jets/s |

Most of the remaining time is spent in Arrow's Parquet decoding and awkward's vectorized expressions. Both are already native code.

## Tests and CI

```bash
pytest tests -q --ignore=tests/test_clearml_integration.py
cd native && cargo test --release
```

Kernel and dataset tests run against every installed backend. The padding and load-range tests are ported from weaver-core. GitHub Actions runs on every push:
- ruff and clippy checks
- `cargo test` on Linux and macOS
- pytest on Python 3.10 and 3.12, with each backend
- a benchmark, reported in the job summary
- builds of the `beaver-native` wheels

## Acknowledgements

The ParT and ParticleNet implementations, the data-config format, the padding semantics, and several tests come from [weaver-core](https://github.com/hqucms/weaver-core) and [particle_transformer](https://github.com/jet-universe/particle_transformer) (MIT, © Huilin Qu).

## License

MIT
