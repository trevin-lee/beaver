"""beaver.nn.model.* must be interchangeable with weaver.nn.model.*.

For every model: same constructor arguments, same state_dict (so weaver checkpoints and the
published ParT weights load), and identical outputs in train and eval mode.
"""

import importlib

import pytest
import torch

from .conftest import require_weaver

require_weaver()


def jets(n=6, p=24, c=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(n, 1, p, dtype=torch.bool)
    for i, k in enumerate(torch.randint(3, p + 1, (n,), generator=g).tolist()):
        mask[i, 0, :k] = True
    pts = torch.randn(n, 2, p, generator=g) * mask
    fts = torch.randn(n, c, p, generator=g) * mask
    pt = torch.rand(n, p, generator=g) * 50 + 1
    eta, phi = torch.randn(n, p, generator=g), torch.rand(n, p, generator=g) * 6.28 - 3.14
    m = torch.rand(n, p, generator=g) * 0.2
    e = torch.sqrt((pt * torch.cosh(eta)) ** 2 + m**2)
    lv = torch.stack([pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta), e], 1) * mask
    return pts, fts, lv, mask.float()


SMALL_PART = dict(
    embed_dims=[32, 64, 32], pair_embed_dims=[16, 16], num_heads=4, num_layers=2, num_cls_layers=1
)

# (module, class, kwargs, which inputs -> forward args)
CASES = [
    (
        "ParticleTransformer",
        "ParticleTransformer",
        dict(input_dim=7, num_classes=5, **SMALL_PART),
        "x v mask",
    ),
    (
        "ParticleTransformer",
        "ParticleTransformer",
        dict(input_dim=7, num_classes=3, version=2, **SMALL_PART),
        "x v mask",
    ),
    (
        "ParticleTransformer",
        "ParticleTransformer",
        dict(input_dim=7, num_classes=4, pair_input_dim=0, fc_params=[(16, 0.1)], **SMALL_PART),
        "x v mask",
    ),
    (
        "ParticleTransformer",
        "ParticleTransformerTagger",
        dict(pf_input_dim=7, sv_input_dim=7, num_classes=5, **SMALL_PART),
        "x v mask x v mask",
    ),
    (
        "ParticleNet",
        "ParticleNet",
        dict(
            input_dims=7,
            num_classes=5,
            conv_params=[(4, (16, 16)), (4, (32, 32))],
            fc_params=[(32, 0.1)],
        ),
        "pts x mask",
    ),
    (
        "ParticleNet",
        "ParticleNetTagger",
        dict(
            pf_features_dims=7,
            sv_features_dims=7,
            num_classes=5,
            conv_params=[(4, (16, 16)), (4, (32, 32))],
            fc_params=[(32, 0.1)],
        ),
        "pts x mask pts x mask",
    ),
    (
        "ParticleNeXt",
        "ParticleNeXt",
        dict(
            feature_input_dim=7,
            num_classes=5,
            node_dim=16,
            edge_dim=4,
            layer_params=[(4, 32, [(4, 1), (2, 1)], 16)],
            fc_params=[(32, 0.1)],
        ),
        "pts x v mask",
    ),
]


def build(pkg, module, cls, kwargs, seed=0):
    torch.manual_seed(seed)
    m = importlib.import_module(f"{pkg}.nn.model.{module}")
    return getattr(m, cls)(**kwargs)


def args_for(spec):
    pts, fts, lv, mask = jets()
    table = {"pts": pts, "x": fts, "v": lv, "mask": mask}
    return [table[k] for k in spec.split()]


@pytest.mark.parametrize("case", CASES, ids=[f"{c[1]}-{i}" for i, c in enumerate(CASES)])
def test_same_state_dict_and_outputs(case):
    module, cls, kwargs, spec = case
    try:
        ref = build("weaver", module, cls, kwargs)
    except TypeError as e:  # keeps the table honest if upstream renames an argument
        pytest.fail(f"weaver rejected test kwargs: {e}")
    new = build("beaver", module, cls, kwargs)

    sd_ref, sd_new = ref.state_dict(), new.state_dict()
    assert list(sd_ref) == list(sd_new)
    for k in sd_ref:
        assert sd_ref[k].shape == sd_new[k].shape, k
    # weaver weights load strictly into beaver (and the same seed gives the same init)
    new.load_state_dict(sd_ref, strict=True)
    for k in sd_ref:
        torch.testing.assert_close(sd_new[k], sd_ref[k], rtol=0, atol=0)

    args = args_for(spec)
    for train in (True, False):
        ref.train(train)
        new.train(train)
        torch.manual_seed(1)
        out_ref = ref(*args)
        torch.manual_seed(1)
        out_new = new(*args)
        torch.testing.assert_close(out_new, out_ref, rtol=0, atol=0)


def test_for_inference_softmax():
    kw = dict(input_dim=7, num_classes=5, for_inference=True, **SMALL_PART)
    ref, new = (
        build("weaver", "ParticleTransformer", "ParticleTransformer", kw),
        build("beaver", "ParticleTransformer", "ParticleTransformer", kw),
    )
    new.load_state_dict(ref.state_dict())
    ref.eval(), new.eval()
    _, x, v, mask = jets()
    torch.testing.assert_close(new(x, v, mask), ref(x, v, mask), rtol=0, atol=0)


def test_focal_loss_and_ranger_match():
    from weaver.nn.loss.focal import FocalLoss as WF
    from weaver.utils.nn.optimizer.ranger import Ranger as WR

    from beaver.nn.loss.focal import FocalLoss as BF
    from beaver.utils.nn.optimizer.ranger import Ranger as BR

    logits, labels = torch.randn(32, 5), torch.randint(0, 5, (32,))
    torch.testing.assert_close(BF(gamma=2)(logits, labels), WF(gamma=2)(logits, labels))

    def run(Opt):
        torch.manual_seed(0)
        lin = torch.nn.Linear(8, 3)
        opt = Opt(lin.parameters(), lr=1e-2)
        for _ in range(12):
            opt.zero_grad()
            lin(torch.randn(16, 8)).pow(2).mean().backward()
            opt.step()
        return lin.weight.detach()

    torch.testing.assert_close(run(BR), run(WR), rtol=0, atol=0)
