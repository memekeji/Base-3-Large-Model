import torch, gc
from typing import Dict
from dataclasses import dataclass

@dataclass
class MemoryStats:
    total_gb: float; used_gb: float; free_gb: float; peak_gb: float; cached_gb: float

class MemoryManager:
    def __init__(self, max_vram_gb=12.0, safety_margin_gb=1.5):
        self.max_vram_gb = max_vram_gb
        self.safety_margin_gb = safety_margin_gb

    def get_memory_stats(self):
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total = props.total_memory / (1024**3)
            used = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            peak = torch.cuda.max_memory_allocated() / (1024**3)
            free = total - used
        else:
            total, used, cached, peak, free = 16.0, 0.0, 0.0, 0.0, 16.0
        return MemoryStats(total_gb=total, used_gb=used, free_gb=free, peak_gb=peak, cached_gb=cached)

    def empty_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def estimate_model_memory(self, model, batch_size=1, num_frames=16, latent_h=40, latent_w=64):
        pc = sum(p.numel() for p in model.parameters())
        tb = pc * 1; fb = pc * 4
        ls = batch_size * num_frames * 4 * latent_h * latent_w * 2
        ab = ls * 3.0 * 4
        return {"param_count": pc, "ternary_param_gb": round(tb/(1024**3),2), "float32_equivalent_gb": round(fb/(1024**3),2), "activation_estimate_gb": round(ab/(1024**3),2), "total_estimate_gb": round((tb+ab)/(1024**3),2)}
