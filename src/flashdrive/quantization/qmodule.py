import torch
import torch.nn as nn


class WQLinear(nn.Module):
    """Transient placeholder used while building a quantized model.

    ``RotateLinearInt4`` instantiates one of these, then ``build_marlin_modules``
    reads its dimensions and swaps it for a ``MarlinW4A8Linear`` before any forward
    pass or weight load — so it only needs to carry the linear's shape. (The original
    AWQ-GEMM forward path lived here but is unreachable at inference.)
    """

    def __init__(self, w_bit, group_size, in_features, out_features, bias, dtype=torch.float16):
        super().__init__()
        if w_bit != 4:
            raise NotImplementedError("Only 4-bit weights are supported.")
        self.in_features = in_features
        self.out_features = out_features
        self.w_bit = w_bit
        self.group_size = group_size if group_size != -1 else in_features
        self.bias = None
