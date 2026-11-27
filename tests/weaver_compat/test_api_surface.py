"""Python API drop-in: what user code imports from `weaver` exists in `beaver`, with the same signature.

Network files, notebooks and custom training scripts import far more than the model classes: the
logger, `DataConfig.load`, `SimpleIterDataset`, `_read_files`/`_write_root`, `_concat`/`_eval_expr`,
the train/evaluate functions in `utils.nn.tools`, `Ranger`, `LRFinder`, even `weaver.train`'s
`train_load`/`test_load`/`model_setup` (some projects monkey-patch those). After find/replace every
one of those names must resolve in beaver and accept the same arguments.
"""

import importlib
import inspect
import pkgutil

import pytest

from .conftest import require_weaver

require_weaver()
import weaver  # noqa: E402

MODULES = sorted(
    m.name
    for m in pkgutil.walk_packages(weaver.__path__, "weaver.")
    if not m.name.endswith("__main__")
)


def _defined_here(module):
    """Functions and classes a module defines (not ones it imports), including underscored ones."""
    for name, obj in vars(module).items():
        if (inspect.isfunction(obj) or inspect.isclass(obj)) and obj.__module__ == module.__name__:
            yield name, obj


def _signature(obj):
    try:
        return inspect.signature(obj)
    except (TypeError, ValueError):
        return None


def _params(sig):
    """Parameter names, kinds and defaults; annotations ignored (beaver's code may add them)."""

    def default(d):  # functions, loggers, ...: a different object in each package; compare by name
        if d is inspect.Parameter.empty or isinstance(
            d, (int, float, str, bytes, bool, tuple, type(None))
        ):
            return d
        return getattr(d, "__qualname__", type(d).__qualname__)

    return [(p.name, p.kind, default(p.default)) for p in sig.parameters.values()]


def _compatible(weaver_params, sb):
    """beaver's signature starts with weaver's parameters; anything it adds is optional."""
    ours = _params(sb)
    extra = list(sb.parameters.values())[len(weaver_params) :]
    return ours[: len(weaver_params)] == weaver_params and all(
        p.default is not inspect.Parameter.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        for p in extra
    )


@pytest.mark.parametrize("name", MODULES)
def test_module_has_weavers_names_and_signatures(name):
    w = importlib.import_module(name)
    b = importlib.import_module(name.replace("weaver", "beaver", 1))
    missing, different = [], []
    for attr, obj in _defined_here(w):
        if not hasattr(b, attr):
            missing.append(attr)
            continue
        targets = [(attr, obj, getattr(b, attr))]
        if inspect.isclass(obj):
            for meth, fn in vars(obj).items():
                if inspect.isfunction(fn) and (not meth.startswith("_") or meth == "__init__"):
                    targets.append((f"{attr}.{meth}", fn, getattr(getattr(b, attr), meth, None)))
        for label, wo, bo in targets:
            if bo is None:
                missing.append(label)
                continue
            sw, sb = _signature(wo), _signature(bo)
            if sw is not None and (sb is None or not _compatible(_params(sw), sb)):
                different.append(f"{label}{sw} vs {sb}")
    assert not missing, f"{name}: missing in beaver: {missing}"
    assert not different, f"{name}: different signatures: {different}"


def test_patching_weaver_train_functions_takes_effect():
    """Projects monkey-patch `weaver.train.train_load` / `model_setup` and then call `main()`:
    beaver.train must look those up as module globals at call time, like weaver does."""
    import beaver.train as bt

    src = inspect.getsource(bt._main)
    for fn in (
        "train_load",
        "test_load",
        "model_setup",
        "optimizer_setup",
        "iotest",
        "save_root",
        "save_parquet",
    ):
        assert f"{fn}(" in src, fn
        assert not hasattr(bt._main, "__wrapped__")
