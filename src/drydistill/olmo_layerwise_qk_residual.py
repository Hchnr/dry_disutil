"""Load an OLMo checkpoint with a per-layer choice of shared or independent Q/K factors."""

from pathlib import Path

from safetensors.torch import load_file

from .olmo_independent_qk_residual import FIELDS, SIDES, install_independent_qk_layer
from .olmo_shared_qk_residual import install_shared_qk_layer
from .width_search import load_variable

FACTOR_FILE = "layerwise_qk_residual.safetensors"
FACTORS = {
    "shared": (("basis", *(f"{s}.{k}" for s in SIDES for k in ("rows", "coefficients", "gains"))),
               install_shared_qk_layer),
    "separate": (tuple(f"{s}.{k}" for s in SIDES for k in FIELDS), install_independent_qk_layer),
}


def load_layerwise_qk_residual(path, device):
    model = load_variable(path, device)
    tensors = load_file(Path(path) / FACTOR_FILE, device=str(device))
    layers = model.model.layers
    layouts = getattr(model.config, "layerwise_qk_factor_layout", None)
    if not isinstance(layouts, list) or len(layouts) != len(layers) or set(layouts) - FACTORS.keys():
        raise ValueError("Residual factor metadata does not cover all decoder layers")
    expected = {f"{i}.{key}" for i, layout in enumerate(layouts) for key in FACTORS[layout][0]}
    if set(tensors) != expected:
        raise ValueError("Residual factor tensors do not match the declared decoder layers")
    for i, (block, layout) in enumerate(zip(layers, layouts, strict=True)):
        names, install = FACTORS[layout]
        install(block.self_attn, {name: tensors[f"{i}.{name}"] for name in names})
    if sum(p.numel() for p in model.parameters()) != model.config.layerwise_qk_residual_parameters:
        raise ValueError("Unexpected physical parameter count after loading layerwise Q/K factors")
    return model.eval()
