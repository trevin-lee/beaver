"""The published ParT / ParticleNet JetClass checkpoints load into beaver and reproduce weaver.

Needs a particle_transformer checkout: BEAVER_PART_REPO=/path/to/particle_transformer.
"""

import importlib
import os
from pathlib import Path

import pytest
import torch

from .conftest import require, require_weaver

require_weaver()
REPO = os.environ.get("BEAVER_PART_REPO")
pytestmark = require(
    bool(REPO) and Path(REPO or ".", "models").is_dir(),
    "BEAVER_PART_REPO must point to a particle_transformer checkout",
)

# checkpoint -> (network config, pf_features dim)
CKPTS = {
    "ParT_kin.pt": ("example_ParticleTransformer.py", 7),
    "ParT_kinpid.pt": ("example_ParticleTransformer.py", 13),
    "ParT_full.pt": ("example_ParticleTransformer.py", 17),
    "ParticleNet_kin.pt": ("example_ParticleNet.py", 7),
    "ParticleNet_full.pt": ("example_ParticleNet.py", 17),
}


class _DataConfig:  # the attributes the example network configs read
    def __init__(self, nfeat):
        self.input_dicts = {
            "pf_points": ["a", "b"],
            "pf_features": [f"f{i}" for i in range(nfeat)],
            "pf_vectors": list("xyzt"),
            "pf_mask": ["m"],
        }
        self.input_names = tuple(self.input_dicts)
        self.input_shapes = {k: (-1, len(v), 128) for k, v in self.input_dicts.items()}
        self.label_value = [f"label_{i}" for i in range(10)]


def load_network(pkg, cfg_file, tmp_path):
    src = Path(REPO, "networks", cfg_file).read_text()
    if pkg == "beaver":
        src = src.replace("weaver", "beaver")  # what a user does with find/replace
    path = tmp_path / f"{pkg}_{cfg_file}"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"{pkg}_{cfg_file[:-3]}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("ckpt", list(CKPTS))
def test_pretrained_checkpoint(ckpt, tmp_path):
    cfg_file, nfeat = CKPTS[ckpt]
    dc = _DataConfig(nfeat)
    state = torch.load(Path(REPO, "models", ckpt), map_location="cpu", weights_only=True)
    outs = []
    for pkg in ("weaver", "beaver"):
        model, info = load_network(pkg, cfg_file, tmp_path).get_model(dc)
        model.load_state_dict(state, strict=True)
        model.eval()
        g = torch.Generator().manual_seed(0)
        n, p = 4, 64
        mask = (torch.arange(p) < torch.randint(5, p, (n, 1), generator=g)).unsqueeze(1).float()
        pt = torch.rand(n, p, generator=g) * 50 + 1
        eta, phi = torch.randn(n, p, generator=g) * 0.3, torch.randn(n, p, generator=g) * 0.3
        e = pt * torch.cosh(eta) + 0.1
        v = (
            torch.stack([pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta), e], 1)
            * mask
        )
        x = torch.randn(n, nfeat, p, generator=g) * mask
        pts = torch.stack([eta, phi], 1) * mask
        with torch.no_grad():
            outs.append(model(pts, x, v, mask))
    torch.testing.assert_close(outs[1], outs[0], rtol=0, atol=0)
