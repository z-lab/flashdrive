import torch, torch.nn as nn
import paroquant_kernels  # noqa: F401 - registers torch.ops.rotation.rotate
from .qmodule import WQLinear


class Rotation(nn.Module):
    def __init__(
        self,
        dim,
        krot=8,
        group_size=128,
        rotation_angles=None,
        rotation_pairs=None,
        channel_scales=None,
    ):
        super().__init__()
        if krot != 8 or group_size != 128:
            raise NotImplementedError()
        assert dim % group_size == 0

        KROT = krot
        GROUP_SIZE = group_size
        num_groups = dim // GROUP_SIZE
        device = "cuda"

        if rotation_angles is None:
            rotation_angles = torch.zeros(
                KROT, dim // 2, device="cuda", dtype=torch.float16
            )

        if rotation_pairs is None:
            single_group_idx_ij = torch.randperm(
                GROUP_SIZE, dtype=torch.int, device=device
            )
            one_krot_layer_idx_ij = single_group_idx_ij.repeat(num_groups)
            rotation_pairs = one_krot_layer_idx_ij.unsqueeze(0).expand(KROT, -1)

        if channel_scales is None:
            channel_scales = torch.ones(1, dim, dtype=torch.half)

        self.register_buffer("theta", rotation_angles.clone().contiguous())
        self.register_buffer("pairs", rotation_pairs.clone().short().contiguous())
        self.register_buffer("channel_scales", channel_scales.clone().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = torch.ops.rotation.rotate(
            x, self.pairs, self.theta, self.channel_scales, 128
        )
        return output


class RotateLinearInt4(nn.Module):

    def __init__(
        self,
        in_feat,
        out_feat,
        bias,
        dtype,
        rotation_angles=None,
        rotation_pairs=None,
        channel_scales=None,
    ):
        super().__init__()
        self.in_features = in_feat
        self.out_features = out_feat
        self.rotation = Rotation(
            in_feat,
            rotation_angles=rotation_angles,
            rotation_pairs=rotation_pairs,
            channel_scales=channel_scales,
        )
        self.qlinear = WQLinear(
            4, 128, self.in_features, self.out_features, bias, dtype=dtype
        )

    @torch.no_grad()
    def forward(self, x):
        x = self.rotation(x)
        x = self.qlinear(x)
        return x
