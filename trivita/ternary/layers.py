import torch, math
import torch.nn as nn
import torch.nn.functional as F
from .tensor import TernaryTensor, _float_to_ternary

class TernaryLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, scale_init=1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        weight = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
        d, s = _float_to_ternary(weight)
        self.register_buffer("weight_data", d.clone())
        self.register_buffer("weight_scale_val", torch.tensor(s))
        if bias:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(torch.empty(out_features, in_features))
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.1
            self.bias = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))
        else:
            self.register_parameter("bias", None)

    def forward(self, input):
        w = self.weight_data.float() * self.weight_scale_val
        return F.linear(input, w, self.bias)


class TernaryConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super().__init__()
        self.stride = stride; self.padding = padding; self.dilation = dilation; self.groups = groups
        kH = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        weight = torch.empty(out_channels, in_channels // groups, kH[0], kH[1])
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
        d, s = _float_to_ternary(weight)
        self.register_buffer("weight_data", d.clone())
        self.register_buffer("weight_scale_val", torch.tensor(s))
        if bias:
            fan_in = in_channels * kH[0] * kH[1] // groups
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.1
            self.bias = nn.Parameter(torch.empty(out_channels).uniform_(-bound, bound))
        else:
            self.register_parameter("bias", None)

    def forward(self, input):
        w = self.weight_data.float() * self.weight_scale_val
        return F.conv2d(input, w, self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)


class TernaryLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        if isinstance(normalized_shape, int): normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape; self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, input):
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)


class TernaryGroupNorm(nn.Module):
    def __init__(self, num_groups, num_channels, eps=1e-5):
        super().__init__()
        self.num_groups = num_groups; self.num_channels = num_channels; self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, input):
        return F.group_norm(input, self.num_groups, self.weight, self.bias, self.eps)


class TernaryAttention(nn.Module):
    def __init__(self, dim, num_heads=8, head_dim=None, dropout=0.0, context_dim=None):
        super().__init__()
        self.dim = dim; self.num_heads = num_heads
        self.head_dim = head_dim or dim // num_heads
        self.inner_dim = self.head_dim * num_heads
        self.scale = self.head_dim ** -0.5
        self.to_q = TernaryLinear(dim, self.inner_dim, bias=False)
        kv_dim = context_dim if context_dim is not None else dim
        self.to_k = TernaryLinear(kv_dim, self.inner_dim, bias=False)
        self.to_v = TernaryLinear(kv_dim, self.inner_dim, bias=False)
        self.to_out = TernaryLinear(self.inner_dim, dim, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context=None, mask=None):
        B, L, C = x.shape
        context = context if context is not None else x
        q = self.to_q(x).reshape(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.to_k(context).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.to_v(context).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None: attn = attn + mask
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, L, self.inner_dim)
        return self.to_out(out)


class TernarySiLU(nn.Module):
    def forward(self, x): return F.silu(x)


class TernaryEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim) * 0.02)

    def forward(self, x):
        return F.embedding(x, self.weight)
