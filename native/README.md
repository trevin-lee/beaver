# beaver-hep-native

Parallel Rust kernels for [beaver](https://github.com/trevin-lee/beaver): they standardize, pad and stack jet features into batches. Install them with beaver:

```bash
pip install "beaver-hep[native]"
```

Beaver uses them automatically when they are installed. They give results bit-identical to weaver's own kernel, which beaver uses without them. Set `BEAVER_BACKEND=weaver` to compare.
