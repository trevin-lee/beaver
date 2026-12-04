"""Bad input to the Rust extension must raise a Python exception, never panic or abort.

A Rust panic surfaces as ``pyo3_runtime.PanicException``, a BaseException that ``except Exception``
does not catch, and an allocation failure aborts the whole process (a DataLoader worker dies with no
traceback). Each case runs in a subprocess so an abort shows up as a failure instead of killing
pytest.
"""

import json
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("beaver_native")


def run_cases(body: str, timeout=300, prelude: str = "") -> list[dict]:
    """Run ``body`` (which calls ``case(name, fn)``) in a fresh interpreter; one JSON line per case."""
    script = (
        textwrap.dedent(
            """
        import json, sys
        import numpy as np
        import beaver_native as bn

        def case(name, fn):
            try:
                fn()
                out = "ok"
            except Exception as e:
                out = "error:" + type(e).__name__
            except BaseException as e:  # PanicException lands here
                out = "BASE:" + type(e).__name__ + ":" + str(e)[:200]
            print(json.dumps({"case": name, "out": out}), flush=True)
        """
        )
        + prelude
        + textwrap.dedent(body)
    )
    p = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=timeout
    )
    results = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    assert p.returncode == 0, (
        f"interpreter died (exit {p.returncode}) after {results[-1:] or 'no case'}:\n"
        f"{p.stderr[-2000:]}"
    )
    return results


def assert_no_panics(results):
    bad = [r for r in results if r["out"].startswith("BASE:")]
    assert not bad, bad


PAD = """
f32 = lambda *a: np.array(a, dtype=np.float32)
i64 = lambda *a: np.array(a, dtype=np.int64)
ones = lambda n: np.ones(n, dtype=np.float32)

def pad(contents, offsets, length=4, nv=None, row_order=None, wrap=False, **over):
    nv = len(contents) if nv is None else nv
    p = dict(centers=np.zeros(nv, np.float32), scales=ones(nv), mins=-5 * ones(nv),
             maxs=5 * ones(nv), do_center=np.zeros(nv, bool), pad_values=np.zeros(nv, np.float32))
    p.update(over)
    return bn.pad_and_stack(contents, offsets, p["centers"], p["scales"], p["mins"], p["maxs"],
                            p["do_center"], p["pad_values"], length, wrap, row_order, False)
"""


def test_pad_and_stack_rejects_bad_input():
    results = run_cases(
        prelude=PAD,
        body="""
        c = f32(1, 2, 3, 4)
        case("valid", lambda: pad([c], i64(0, 2, 4)))
        case("empty offsets", lambda: pad([c], i64()))
        case("decreasing offsets", lambda: pad([c], i64(0, 3, 2)))
        case("negative offsets", lambda: pad([c], i64(-1, 2)))
        case("offsets past content", lambda: pad([c], i64(0, 2, 9)))
        case("offsets near i64 max", lambda: pad([c], i64(0, 2**63 - 1)))
        case("fewer params than contents", lambda: pad([c, c], i64(0, 4), nv=1))
        case("no contents", lambda: pad([], i64(0, 0, 0)))
        case("row_order out of range", lambda: pad([c], i64(0, 4), row_order=i64(1)))
        case("row_order negative", lambda: pad([c], i64(0, 4), row_order=i64(-1)))
        case("row_order empty", lambda: pad([c], i64(0, 4), row_order=i64()))
        case("negative length", lambda: pad([c], i64(0, 4), length=-1))
        case("zero length", lambda: pad([c], i64(0, 4), length=0))
        case("wrap over empty rows", lambda: pad([c], i64(0, 0, 0, 4), wrap=True))
        case("non-contiguous content", lambda: pad([np.arange(8, dtype=np.float32)[::2]], i64(0, 4)))
        case("float64 content", lambda: pad([c.astype(np.float64)], i64(0, 4)))
        case("int32 offsets", lambda: pad([c], np.array([0, 4], np.int32)))
        case("2-D content", lambda: pad([c.reshape(2, 2)], i64(0, 4)))
        """,
    )
    out = {r["case"]: r["out"] for r in results}
    assert_no_panics(results)
    assert out["valid"] == "ok" and out["zero length"] == "ok" and out["row_order empty"] == "ok"
    for name, result in out.items():
        if name not in (
            "valid",
            "zero length",
            "row_order empty",
            "wrap over empty rows",
            "no contents",
        ):
            assert result.startswith("error:"), (name, result)


def test_pad_and_stack_huge_output_raises():
    """rows x vars x length too large to allocate: a Python error, not an abort or a wrapped size."""
    results = run_cases(
        prelude=PAD,
        body="""
        offsets = np.arange(0, 100_001, dtype=np.int64)
        c = np.ones(100_000, np.float32)
        case("1e5 rows x 1e9 length", lambda: pad([c], offsets, length=10**9))
        case("length overflowing usize", lambda: pad([c, c, c], offsets, length=2**62))
        """,
    )
    assert_no_panics(results)
    for r in results:
        assert r["out"] in ("error:ValueError", "error:OverflowError"), r


def _corruptions(data: bytes, rng, n):
    yield "empty", b""
    yield "header only", data[:4]
    yield "no footer", data[:-8]
    yield "half", data[: len(data) // 2]
    yield "footer magic only", b"PAR1" * 2
    for i in range(n):
        b = bytearray(data)
        kind = i % 3
        if kind == 0:  # truncate anywhere
            yield f"truncate-{i}", bytes(b[: rng.integers(0, len(b))])
        elif kind == 1:  # flip bytes anywhere (data pages, page headers, footer)
            for _ in range(rng.integers(1, 8)):
                b[rng.integers(0, len(b))] ^= 1 << int(rng.integers(0, 8))
            yield f"flip-{i}", bytes(b)
        else:  # corrupt the footer (thrift metadata) specifically
            meta_len = int.from_bytes(data[-8:-4], "little")
            start = max(4, len(b) - 8 - meta_len)
            for _ in range(rng.integers(1, 6)):
                b[rng.integers(start, len(b) - 8)] = int(rng.integers(0, 256))
            yield f"footer-{i}", bytes(b)


@pytest.mark.timeout(900)
def test_read_parquet_corrupt_files_raise(tmp_path):
    """Truncated and bit-flipped parquet files, read by the Rust reader (beaver's YAML mode)."""
    import awkward as ak
    import numpy as np

    rng = np.random.default_rng(0)
    counts = rng.integers(0, 20, 500)
    table = ak.Array(
        {
            "jag": ak.unflatten(rng.normal(size=counts.sum()).astype(np.float32), counts),
            "f32": rng.normal(size=500).astype(np.float32),
            "f64": rng.normal(size=500),
            "i64": rng.integers(0, 9, 500),
            "flag": rng.random(500) < 0.5,
        }
    )
    good = tmp_path / "good.parquet"
    ak.to_parquet(table, good, row_group_size=120)
    data = good.read_bytes()
    paths = []
    for name, blob in _corruptions(data, rng, 240):
        p = tmp_path / f"{name}.parquet"
        p.write_bytes(blob)
        paths.append(str(p))
    results = run_cases(
        f"""
        cols = ["jag", "f32", "f64", "i64", "flag"]
        case("good", lambda: bn.read_parquet([({str(good)!r}, 0, 500)], cols))
        case("missing file", lambda: bn.read_parquet([("/nonexistent.parquet", 0, 10)], cols))
        case("missing column", lambda: bn.read_parquet([({str(good)!r}, 0, 500)], ["nope"]))
        case("range past end", lambda: bn.read_parquet([({str(good)!r}, 400, 900)], cols))
        case("reversed range", lambda: bn.read_parquet([({str(good)!r}, 300, 100)], cols))
        case("negative range", lambda: bn.read_parquet([({str(good)!r}, -5, 10)], cols))
        for p in {paths!r}:
            case("num_rows " + p.rsplit("/", 1)[-1], lambda p=p: bn.parquet_num_rows(p))
            case("read " + p.rsplit("/", 1)[-1], lambda p=p: bn.read_parquet([(p, 0, 500)], cols))
        """,
        timeout=800,
    )
    out = {r["case"]: r["out"] for r in results}
    assert out["good"] == "ok"
    assert out["missing file"].startswith("error:") and out["missing column"].startswith("error:")
    assert_no_panics(results)
