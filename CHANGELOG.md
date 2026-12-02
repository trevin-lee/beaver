# Changelog

## 0.1.0

First release: a drop-in replacement for weaver-core 0.5.5.

- Takes weaver's command line, data configs and network files, and gives bit-identical results on CPU.
- Loads data faster: DataLoader workers build whole batches, ROOT files stay open between fetches, and the optional Rust kernels (`beaver-hep-native`) pad, standardize and stack in parallel.
- Fixes weaver bugs: the DDP test-phase deadlock, DDP directory races, crashes on partial Parquet fetches, and DataLoader workers under `spawn` (macOS, Windows).
- Adds a YAML configuration mode (`beaver train`, `predict`, `export`).
