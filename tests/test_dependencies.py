"""`pip install beaver-core` brings everything weaver mode needs, like `pip install weaver-core` does.

The weaver-compat tests run in an environment that also has weaver-core installed, which pulls in
weaver's dependencies and would hide a missing one in beaver. So this checks the declaration
itself: every third-party module beaver's weaver-mode code imports, plus the ones it reaches
indirectly (tensorboard via torch.utils.tensorboard, lz4/xxhash for uproot's LZ4 ROOT output),
must come from a distribution listed in pyproject's `dependencies`.
"""

import ast
import importlib.metadata as md
import re
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

ROOT = Path(__file__).resolve().parents[1]
WEAVER_MODE = [ROOT / "src/beaver/train.py", *sorted((ROOT / "src/beaver/utils").rglob("*.py"))]

# imported by beaver's weaver-mode code only where weaver-core doesn't require them either
OPTIONAL = {
    "apex": "lr_finder: NVIDIA apex amp, optional in weaver",
    "timm": "flops_counter: optional model hooks in weaver",
    "torchvision": "flops_counter: optional model hooks in weaver",
    "onnxruntime": "--export-onnx check; beaver[onnx] extra",
    "awkward0": ".awkd input: weaver's reader needs ak.from_awkward0, which awkward 2 removed",
}
# needed at run time without a direct import
INDIRECT = {
    "tensorboard": "--tensorboard (torch.utils.tensorboard.SummaryWriter)",
    "lz4": "ROOT prediction output (uproot.LZ4)",
    "xxhash": "ROOT prediction output (uproot.LZ4)",
}


def imported_modules():
    mods = set()
    for f in WEAVER_MODE:
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
    return {m for m in mods if m not in sys.stdlib_module_names and m != "beaver"}


def declared():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    return {re.split(r"[<>=!~\[; ]", d, maxsplit=1)[0].lower().replace("_", "-") for d in deps}


# import name -> distribution, for when packages_distributions() can't tell (seen on CI)
ALIASES = {"sklearn": "scikit-learn", "yaml": "pyyaml", "tables": "tables"}


def test_weaver_mode_dependencies_are_declared():
    dists = md.packages_distributions()
    have = declared()
    missing = []
    for mod in sorted((imported_modules() - set(OPTIONAL)) | set(INDIRECT)):
        names = {d.lower().replace("_", "-") for d in dists.get(mod, [ALIASES.get(mod, mod)])}
        if not names & have:
            missing.append(f"{mod} ({INDIRECT.get(mod, 'imported')}) -> {sorted(names)}")
    assert not missing, "not in pyproject dependencies: " + "; ".join(missing)
