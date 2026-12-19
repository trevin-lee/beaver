<p align="center">
  <img src="https://raw.githubusercontent.com/trevin-lee/beaver/main/docs/assets/banner.svg" alt="beaver: a drop-in replacement for weaver-core" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/beaver-hep/"><img src="https://img.shields.io/pypi/v/beaver-hep?color=d98a3a&label=PyPI" alt="PyPI version"></a>
  <a href="https://pypi.org/project/beaver-hep/"><img src="https://img.shields.io/pypi/pyversions/beaver-hep?color=5d5148" alt="Python versions"></a>
  <a href="https://github.com/trevin-lee/beaver/actions/workflows/ci.yml"><img src="https://github.com/trevin-lee/beaver/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/trevin-lee/beaver/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-5d5148" alt="MIT license"></a>
</p>

beaver builds on [weaver-core](https://github.com/hqucms/weaver-core) by Huilin Qu and is a drop-in replacement for its 0.5.5 release. It takes the same command line, data configs and network files, gives the same results, and loads data faster. It also includes [a few fixes](#fixes-relative-to-weaver-core-055) for multi-GPU runs, small validation sets and macOS workers.

Replace "weaver" with "beaver" in your training scripts and network files, and everything else stays the same:

<p align="center">
  <img src="https://raw.githubusercontent.com/trevin-lee/beaver/main/docs/assets/demo.gif" alt="VS Code on a particle_transformer checkout: train_JetClass.sh runs with weaver at 6,219 jets/s; Replace in Files swaps weaver for beaver in 18 places across 7 files; the same command then runs at 9,427 jets/s" width="100%">
</p>
<sub>PFN from ParT's <code>train_JetClass.sh</code> on the JetClass files, one GTX 1080 Ti. The terminal replays real runs of the same command, sped up 6×, each up to its epoch summary. Made with <a href="https://github.com/trevin-lee/reelscript">reelscript</a>.</sub>

## Switching from weaver

```bash
pip install "beaver-hep[native]"
```

`[native]` adds the Rust kernels (`beaver-hep-native`). They have prebuilt wheels for Python 3.10–3.14 on Linux (x86_64, aarch64) and macOS (arm64); elsewhere pip builds them from source, which needs a [Rust toolchain](https://rustup.rs). `pip install beaver-hep` alone also works, using weaver's own kernel.

Then, in your project (for example a checkout of [particle_transformer](https://github.com/jet-universe/particle_transformer)):

```bash
grep -rl weaver . --exclude-dir=.git | xargs sed -i 's/weaver/beaver/g'    # macOS: sed -i ''
./train_JetClass.sh ParT full
```

The scripts now call `beaver` instead of `weaver`, and network files import `beaver.nn.model...` and `beaver.utils.logger`. The package is called `beaver-hep`. The find/replace turns a `weaver-core` requirement into `beaver-core`, which does not exist on PyPI: change it to `beaver-hep` by hand.

**What stays the same:**
- **Command line:** every `weaver` argument, with the same defaults. This covers training, `--predict`, `--export-onnx`, `--io-test`, `--lr-finder`, the `--demo` profiler, cross-validation, in-memory and steps-per-epoch modes, and `torchrun` DDP.
- **Data configs:** read as they are.
- **Network-file hooks:** `get_model`, `get_loss`, `get_train_fn`, `get_evaluate_fn`, `init_opt` and TensorBoard custom functions.
- **Outputs:** checkpoints, ROOT/Parquet predictions, ONNX, auto-generated data YAML, logs and TensorBoard.
- **The Python API:** every function and class in every `weaver` module exists in `beaver` with a compatible signature. That includes code that imports `SimpleIterDataset`, `_read_files`, the training loops or `weaver.train` internals.
- **Results:** with the same seeds, beaver feeds the model the same batches in the same order as weaver. On CPU, checkpoints and predictions are bit-identical.

The test suite checks this by running 66 weaver workflows with weaver and with beaver and comparing every output file. The workflows cover each network example, data format, splitting option, scheduler, selection, output format and hook.

## Speed

Beaver keeps weaver's data pipeline and changes how it runs:
- **Whole batches:** the DataLoader workers build whole batches instead of single jets.
- **Rust kernels:** padding, standardization and stacking run in parallel Rust kernels (`beaver-hep-native`). Without them, beaver runs weaver's own kernel.
- **ROOT files stay open:** files are kept open between fetches instead of being reopened and re-parsed every time.
- **ROOT baskets decoded in Rust:** with `beaver-hep-native`, the baskets of numeric branches (flat values, `std::vector`, `T[n]` arrays; ZLIB, LZ4 or ZSTD) are read, decompressed and decoded in parallel, 3.5–5× faster than uproot on JetClass, with identical arrays. uproot still reads each file's metadata and any branch it doesn't cover.

Models whose data loading is the bottleneck (PFN, P-CNN, and any model on a fast GPU) train about twice as fast. Models whose GPU compute is the bottleneck (ParT, ParticleNet) train at the same speed, and their validation and test phases still run faster.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/trevin-lee/beaver/main/docs/assets/speed-dark.svg">
  <img src="https://raw.githubusercontent.com/trevin-lee/beaver/main/docs/assets/speed-light.svg" alt="Speed with beaver relative to weaver on one NVIDIA A10. Training: PFN 2.12x, P-CNN 2.05x, ParticleNet 1.00x, ParT 0.97x. Validation: PFN 2.90x, P-CNN 2.02x, ParticleNet 1.23x, ParT 1.51x." width="100%">
</picture>

**ParT's `train_JetClass.sh` on the real JetClass files, 1 GPU (NVIDIA A10), `--num-workers 2`:**

| model | weaver (jets/s) | beaver (jets/s) | training | validation | peak memory |
|---|---|---|---|---|---|
| PFN | 15,371 | 32,574 | **2.12×** | 2.90× | 34.0 → 28.1 GiB |
| P-CNN | 15,622 | 31,984 | **2.05×** | 2.02× | 34.7 → 32.6 GiB |
| ParticleNet | 2,749 | 2,749 | 1.00× | 1.23× | 32.2 → 30.4 GiB |
| ParT | 3,131 | 3,036 | 0.97× | 1.51× | 32.1 → 30.5 GiB |

- **Training** speed is jets/s in the second epoch, the mean of two rounds.
- **`--predict` on 1M test jets:** PFN 2.11× faster, ParT 1.21× faster.
- **1 GTX 1080 Ti** (the demo above): PFN 6,219 → 9,427 jets/s, 1.52× faster.

**Multi-GPU: `DDP_NGPUS=6 ./train_JetClass.sh`, full features, 6× GTX 1080 Ti sharing 40 CPUs, JetClass ROOT files on NFS:**

| model | weaver (jets/s per GPU) | beaver (jets/s per GPU) | training, epoch 1 / 2 | validation, epoch 1 / 2 |
|---|---|---|---|---|
| PFN | 5,563 / 5,797 | 9,822 / 11,649 | **1.77× / 2.01×** | 1.57× / 1.83× |
| ParT | 693 / 710 | 698 / 705 | 1.01× / 0.99× | 1.17× / 1.00× |

In both runs weaver's test phase deadlocked (NCCL timeout after 10 minutes) and wrote no predictions; beaver wrote them.

- **Data loading alone** (1000 files, `--fetch-step 0.01`, 16 CPUs): 2.48×, 2.47× and 2.29× faster with 1, 2 and 4 workers, and the first batch arrives sooner (with 4 workers, 18 s → 14 s).

**CPU only (`tests/weaver_compat/test_speed.py`, 16 CPUs, synthetic files laid out like JetClass):**

| test | weaver (jets/s) | beaver (jets/s) | speedup |
|---|---|---|---|
| loading Parquet, 2 workers | 17,509 | 40,768 | 2.33× |
| loading Parquet, no workers | 20,260 | 41,381 | 2.04× |
| loading ROOT, 2 workers | 15,803 | 28,221 | 1.79× |
| loading HDF5, 2 workers | 51,613 | 84,767 | 1.64× |
| loading ROOT, tiny fetches | 4,960 | 16,598 | 3.35× |
| loading Parquet, tiny fetches | 5,103 | 4,902 | 0.96× |
| training, light model | 14,577 | 17,999 | 1.23× |
| `--predict`, light model | 11,488 | 15,954 | 1.39× |

With tiny fetches (a few hundred jets per file), Parquet loading is limited by decoding whole row groups, which both packages must do.

## Fixes relative to weaver-core 0.5.5

| weaver 0.5.5 | beaver |
|---|---|
| **Multi-GPU (DDP):** training works, but the test phase deadlocks. NCCL aborts after 10 minutes and no predictions are written. Seen on NRP A100s and on 2× GTX 1080 Ti. | Runs the test phase and writes the predictions. |
| **DDP ranks** race to create the log and checkpoint directories (`FileExistsError`). | Creates them safely. |
| **A fetch that takes part of one Parquet file** crashes (`ValueError: could not broadcast input array`). This happens with a single validation file, `--fetch-by-files`, `--data-fraction`, or workers with one file each. | Loads it. |
| **DataLoader workers under `spawn`**, the default on macOS and Windows, crash (`RecursionError` in `DataConfig`). | Works under `spawn` and `fork`. |
| **DDP ranks with different amounts of data** (e.g. 3 files on 2 GPUs): the rank that runs out first moves on to validation while the others wait in the gradient all-reduce, until NCCL's 10-minute timeout. | Every rank ends the epoch at the same batch. |
| **DDP on CPU** (`--gpus '' --backend gloo`) crashes. | Runs one CPU process per rank. |
| **A selection that removes every event of a fetch** crashes training (`ValueError: not enough values to unpack`), e.g. a tight selection with `--fetch-by-files` or a small `--fetch-step`. | Skips that fetch. |
| **Checkpoints are written in place**, so a full disk or Ctrl-C during a save leaves a truncated `_best_epoch_state.pt` or `_epoch-N_state.pt` that `--predict` and `--load-epoch` can't read. | Writes each checkpoint to a temporary file and renames it into place. |

Beaver keeps weaver's behaviour everywhere else, including its limitations:
- Schedulers like `flat+linear` need `--steps-per-epoch`.
- `--demo` fails on very small files.
- Named file groups are ordered by Python's hash seed, so set `PYTHONHASHSEED` to make runs repeatable.

## Settings

| variable | default | effect |
|---|---|---|
| `BEAVER_BACKEND` | `auto` | `rust` (beaver-hep-native) or `weaver` (weaver's own kernel); `auto` uses Rust if `beaver-hep-native` is installed. Both give identical results. |
| `BEAVER_WORKER_THREADS` | CPUs ÷ workers | Rust threads per DataLoader worker. CPU training uses 1 to leave the cores to PyTorch. |
| `RAYON_NUM_THREADS` | | Overrides the Rust thread count everywhere. |
| `BEAVER_ROOT_READER` | `auto` | `rust` decodes ROOT baskets in beaver-hep-native, `uproot` reads them with uproot as weaver does; `auto` uses Rust if it is installed and `BEAVER_BACKEND` is not `weaver`. Both give identical arrays. |
| `BEAVER_KEEP_FILES_OPEN` | `1` | `0` reopens ROOT files on every fetch, as weaver does. |
| `BEAVER_MAX_OPEN_FILES` | half the open-file limit, at most 4096 | ROOT files kept open per process. Each holds its TTree index in memory: about 35 KB for a JetClass file read by the Rust ROOT reader, 1.5 MB when uproot reads its metadata. Lower this when memory is tight. |
| `BEAVER_LOADER` | `batches` | `samples` restores weaver's per-jet DataLoader, for comparison. |

## Beaver's own YAML mode

Beaver also has a configuration-file interface:

```bash
beaver train examples/top_landscape/part.yaml
torchrun --nproc_per_node=4 -m beaver.cli train examples/jetclass/part.yaml
beaver predict examples/top_landscape/part.yaml   # scores and observers to Parquet
beaver export  examples/top_landscape/part.yaml   # ONNX and preprocessing JSON
```

A config file has four sections:
- **`train`:** see `TrainConfig`.
- **`data`:** a weaver data YAML, plus `train_path`/`val_path`/`test_path` globs.
- **`model`:** `name`, `params`, and optionally `inputs`, which maps forward arguments to data groups. Register your own models with `@register_model`.
- **`tracking`:** ClearML, MLflow or none.

Training resumes from `checkpoint_dir/last.pt` when that file exists.

## Tests

```bash
pip install -e ".[dev,onnx]" ./native "weaver-core==0.5.5"
git clone https://github.com/jet-universe/particle_transformer /path/to/particle_transformer
BEAVER_PART_REPO=/path/to/particle_transformer PYTHONHASHSEED=0 pytest tests -n auto
BEAVER_SPEED=1 pytest tests/weaver_compat/test_speed.py -s   # timing; on a quiet machine
cd native && cargo test --release
```

- `tests/weaver_compat` runs weaver and beaver side by side. It skips when weaver-core or the particle_transformer checkout is missing, and CI sets `BEAVER_COMPAT_REQUIRED=1` so those skips fail instead.
- Kernel and dataset tests run against both backends and check that Rust matches weaver's kernel bit for bit.
- ROOT reader tests check that the Rust basket decoder matches uproot bit for bit, on files written by ROOT (`std::vector` and `T[n]` branches of every numeric type, each compression algorithm; `tests/data/make_root_fixtures.py`) and by uproot, and that XZ, embedded baskets and corrupt baskets fall back to uproot or raise as uproot does.
- `tests/weaver_compat/test_fuzz.py` generates random data configs, files and loader options (empty files and jets, NaN and ±inf, float64 and integer columns, chained `new_variables`, selections, reweighting, workers) and requires beaver's batches to equal weaver's whenever weaver succeeds. CI runs 30 cases; `BEAVER_FUZZ_EXAMPLES=250 BEAVER_FUZZ_SHARDS=8 pytest tests/weaver_compat/test_fuzz.py -n 8` runs a long campaign.
- Fault tests check that damaged or deleted files, killed workers, interrupted checkpoint saves, uneven DDP ranks and a low open-file limit end in a clear error or a correct result, never a hang, and that bad input to the Rust extension (including truncated and bit-flipped Parquet files) raises a Python exception instead of panicking or aborting.
- CI runs ruff, clippy, `cargo test`, and pytest on Python 3.10 and 3.12 with each backend and on 3.14 with Rust, on Linux and on macOS (where DataLoader workers use `spawn`), and builds wheels for Python 3.10–3.14 on Linux (x86_64, aarch64) and macOS (arm64). It also runs the suite in an environment with only beaver installed, to catch any dependency that only weaver brings in.

## Acknowledgements

Beaver contains code from [weaver-core](https://github.com/hqucms/weaver-core) (© 2020 Huilin Qu) and [particle_transformer](https://github.com/jet-universe/particle_transformer) (© 2022 Huilin Qu, Congqiao Li, Sitian Qian), both MIT-licensed. Vendored files say so at the top. The ParT and ParticleNet models, the data-config format, the padding semantics, and several tests come from them.

## License

MIT. See [LICENSE](https://github.com/trevin-lee/beaver/blob/main/LICENSE). [NOTICE](https://github.com/trevin-lee/beaver/blob/main/NOTICE) reproduces the licenses of the weaver-core and particle_transformer code beaver includes.
