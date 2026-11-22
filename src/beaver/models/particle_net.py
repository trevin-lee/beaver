"""ParticleNet for beaver's YAML mode: weaver's implementation, registered by name.

The model code lives in ``beaver.nn.model.ParticleNet`` (vendored from weaver-core).
"""

from __future__ import annotations

from beaver.nn.model.ParticleNet import ParticleNet as _ParticleNet

from .registry import register_model


@register_model("particle_net")
class ParticleNet(_ParticleNet):
    """weaver's ParticleNet; forward(points, features, mask=None).

    Takes ``input_dim`` like the other registered models (weaver calls it ``input_dims``); the
    state_dict is weaver's.
    """

    default_inputs = {"points": "pf_points", "features": "pf_features", "mask": "pf_mask"}

    def __init__(self, input_dim: int, num_classes: int, **kwargs):
        super().__init__(input_dims=input_dim, num_classes=num_classes, **kwargs)
