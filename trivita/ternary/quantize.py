import torch

def ternary_quantize(tensor, scale=None):
    if scale is None: scale = tensor.abs().mean().item() or 0.01
    return (tensor / scale).round().clamp(-1, 1).to(torch.int8), scale

def ternary_quantize_ste(tensor, scale=None):
    if scale is None: scale = tensor.abs().mean().item() or 0.01
    q = (tensor / scale).round().clamp(-1, 1)
    return tensor + (q - tensor).detach(), scale
