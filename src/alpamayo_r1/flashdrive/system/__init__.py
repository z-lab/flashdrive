from .patches import patch_for_torch_compile, fuse_expert_projections, StaticCache

__all__ = [
    "patch_for_torch_compile",
    "fuse_expert_projections",
    "StaticCache",
]