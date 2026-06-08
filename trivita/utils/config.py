import os, yaml
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

@dataclass
class ModelConfig:
    latent_channels: int = 4
    model_channels: int = 320
    channel_mult: list = field(default_factory=lambda: [1, 1, 2, 2, 4])
    num_heads: int = 8
    num_frames: int = 16
    vae_base_channels: int = 64
    scaling_factor: float = 0.18215

@dataclass
class InferenceConfig:
    num_inference_steps: int = 25
    guidance_scale: float = 7.5
    height: int = 320
    width: int = 512
    num_frames: int = 16
    fps: int = 24
    seed: Optional[int] = None
    use_fp16: bool = True

@dataclass
class ApiConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    request_timeout: int = 600

@dataclass
class VideoModelConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    device: str = "auto"
    checkpoint_path: Optional[str] = None
    log_level: str = "INFO"

def load_config(config_path: Optional[str] = None) -> VideoModelConfig:
    if config_path is None:
        config_path = os.environ.get("VIDEO_MODEL_CONFIG", "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cfg = VideoModelConfig()
        if "model" in data:
            m = data["model"]
            cfg.model = ModelConfig(
                latent_channels=m.get("latent_channels", 4),
                model_channels=m.get("model_channels", 320),
                num_frames=m.get("num_frames", 16),
            )
        if "inference" in data:
            i = data["inference"]
            cfg.inference = InferenceConfig(
                num_inference_steps=i.get("num_inference_steps", 25),
                guidance_scale=i.get("guidance_scale", 7.5),
                height=i.get("height", 320), width=i.get("width", 512),
                num_frames=i.get("num_frames", 16), fps=i.get("fps", 24),
                seed=i.get("seed"), use_fp16=i.get("use_fp16", True),
            )
        if "api" in data:
            a = data["api"]
            cfg.api = ApiConfig(
                host=a.get("host", "0.0.0.0"), port=a.get("port", 8000),
                workers=a.get("workers", 1),
                request_timeout=a.get("request_timeout", 600),
            )
        cfg.device = data.get("device", "auto")
        cfg.checkpoint_path = data.get("checkpoint_path")
        cfg.log_level = data.get("log_level", "INFO")
        return cfg
    return VideoModelConfig()
