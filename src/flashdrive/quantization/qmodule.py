import torch
import torch.nn as nn

_awq_ops_loaded = False


def _ensure_awq_ops():
    global _awq_ops_loaded
    if not _awq_ops_loaded:
        from . import gemv_op  # noqa: F401
        from . import gemm_op  # noqa: F401
        _awq_ops_loaded = True



def make_divisible(c, divisor):
    return (c + divisor - 1) // divisor


def calculate_zeros_width(in_features, group_size=128, pack_num=8):
    if group_size >= 128:
        size_multiplier = 1
    elif group_size == 64:
        size_multiplier = 2
    elif group_size == 32:
        size_multiplier = 4
    else:
        raise NotImplementedError

    base_width = make_divisible(in_features // group_size, pack_num)
    base_width = make_divisible(base_width, size_multiplier) * size_multiplier
    return base_width


class WQLinear(nn.Module):
    def __init__(
        self, w_bit, group_size, in_features, out_features, bias, dtype=torch.float16
    ):
        super().__init__()

        if w_bit not in [4]:
            raise NotImplementedError("Only 4-bit are supported for now.")

        self.in_features = in_features
        self.out_features = out_features
        self.w_bit = w_bit
        self.group_size = group_size if group_size != -1 else in_features
        self.split_k_iters = 8
        self.interleave = 4
        assert self.in_features % self.group_size == 0
        assert out_features % (32 // self.w_bit) == 0
        pack_num = 32 // self.w_bit
        int16_pack_num = 16 // self.w_bit

        assert out_features % (self.interleave) == 0
        self.register_buffer(
            "qweight",
            torch.zeros(
                (
                    out_features // self.interleave,
                    in_features // int16_pack_num * self.interleave,
                ),
                dtype=torch.int16,
            ),
        )
        self.register_buffer(
            "scales",
            torch.zeros(
                (
                    calculate_zeros_width(in_features, self.group_size) * pack_num,
                    out_features,
                ),
                dtype=dtype,
            ),
        )
        self.register_buffer(
            "scaled_zeros",
            torch.zeros(
                (
                    calculate_zeros_width(in_features, self.group_size) * pack_num,
                    out_features,
                ),
                dtype=dtype,
            ),
        )

        if bias:
            self.register_buffer("bias", torch.zeros((out_features), dtype=dtype))
        else:
            self.bias = None

    @torch.no_grad()
    def forward(self, inputs):
        _ensure_awq_ops()
        if inputs.numel() / inputs.shape[-1] < 8:
            out = torch.ops.awq.gemv(
                inputs,
                self.qweight,
                self.scales,
                self.scaled_zeros,
                self.group_size,
                self.interleave,
            )
        else:
            out = torch.ops.awq.gemm(
            inputs,
            self.qweight,
            self.scales,
            self.scaled_zeros,
            self.interleave,
        )
    

        out = out + self.bias if self.bias is not None else out
        return out

    def extra_repr(self) -> str:
        return (
            "in_features={}, out_features={}, bias={}, w_bit={}, group_size={}".format(
                self.in_features,
                self.out_features,
                self.bias is not None,
                self.w_bit,
                self.group_size,
            )
        )
