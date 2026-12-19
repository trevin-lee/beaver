# Changelog

## Unreleased

- ROOT baskets are decoded in Rust (`beaver-hep-native`): read, decompressed and decoded in parallel without the GIL, with arrays identical to uproot's. On JetClass, reading is 3.5× faster on one thread and 4.8× on four; one data-loading process delivers 47k jets/s instead of 23k; PFN trains at 11.3k jets/s instead of 9.2k on a GTX 1080 Ti (6.2k with weaver). Branches the decoder doesn't cover (other types, embedded baskets, XZ, remote files) are read by uproot as before. `BEAVER_ROOT_READER=uproot` turns it off.
- ROOT tree metadata is read in Rust as well, instead of uproot deserializing every branch in Python (17 ms per JetClass file); uproot opens a file only when a branch or file needs it. A DataLoader worker gets its first JetClass batch in 2.4 s instead of 8.8 s (4 workers, 250 files each), which makes a short 819k-jet PFN epoch 29% faster (34.7k jets/s instead of 27.0k).
- Planning an epoch's reads no longer calls `np.clip` once per file and fetch step, or formats a list of every read when debug logging is off. A worker's first JetClass batch takes 1.4 s instead of 2.0 s.
- All files of a fetch are decoded in one parallel Rust pass: 254k jets/s instead of 158k on 2 threads.
- The Rust pad kernel reuses its output buffers and prefetches shuffled rows: 472k jets/s instead of 212k on one thread, 1.29M instead of 274k on four.

## 0.1.1

Fixes found by new adversarial tests (random configs compared with weaver, fault injection, resource limits):
- Batches now equal weaver's for float64 and integer columns, and for clip ranges with min > max, in input groups weaver standardizes per variable (raw and derived variables mixed, fetch starting mid-file). They differed in the last bit.
- A fetch whose events all fail the selection is skipped instead of crashing training (a weaver bug).
- Checkpoints are written atomically, so a full disk or Ctrl-C can't leave a truncated one (a weaver bug).
- DDP ranks with different amounts of data no longer hang at the end of an epoch (a weaver bug), and DDP runs on CPU with `--gpus '' --backend gloo`.
- An oversized padded output raises an error instead of aborting the process.
- `BEAVER_MAX_OPEN_FILES` caps the ROOT files kept open per process, to bound their memory.
- Dependency minimums raised to versions the test suite passes on, following weaver-core 0.5.5's.

## 0.1.0

First release: a drop-in replacement for weaver-core 0.5.5.

- Takes weaver's command line, data configs and network files, and gives bit-identical results on CPU.
- Loads data faster: DataLoader workers build whole batches, ROOT files stay open between fetches, and the optional Rust kernels (`beaver-hep-native`) pad, standardize and stack in parallel.
- Fixes relative to weaver-core 0.5.5: the DDP test-phase deadlock, DDP directory races, crashes on partial Parquet fetches, and DataLoader workers under `spawn` (macOS, Windows).
- Adds a YAML configuration mode (`beaver train`, `predict`, `export`).
