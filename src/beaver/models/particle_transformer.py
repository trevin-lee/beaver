"""Particle Transformer for beaver's YAML mode: weaver's implementation, registered by name.

The model code lives in ``beaver.nn.model.ParticleTransformer`` (vendored from weaver-core, so
weaver checkpoints and network configs work unchanged); this module only adds the registry name
and the default mapping from forward arguments to data-config input groups.
"""

from __future__ import annotations

from beaver.nn.model.ParticleTransformer import ParticleTransformer as _ParticleTransformer
from beaver.nn.model.ParticleTransformer import SequenceTrimmer, pairwise_lv_fts_pp  # noqa: F401

from .registry import register_model


@register_model("particle_transformer")
class ParticleTransformer(_ParticleTransformer):
    """weaver's ParticleTransformer; forward(x, v=None, mask=None)."""

    default_inputs = {"x": "pf_features", "v": "pf_vectors", "mask": "pf_mask"}
