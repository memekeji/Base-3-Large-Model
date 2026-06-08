import torch
import torch.nn.functional as F

def ternary_matmul(input, weight_data, weight_scale, bias=None):
    w = weight_data.float() * weight_scale
    return F.linear(input, w, bias)

def ternary_conv2d(input, weight_data, weight_scale, bias=None, stride=1, padding=0, dilation=1, groups=1):
    w = weight_data.float() * weight_scale
    return F.conv2d(input, w, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)

def ternary_group_norm(input, num_groups, weight, bias, eps=1e-5):
    return F.group_norm(input, num_groups, weight, bias, eps)

def ternary_layer_norm(input, normalized_shape, weight, bias, eps=1e-5):
    return F.layer_norm(input, normalized_shape, weight, bias, eps)
