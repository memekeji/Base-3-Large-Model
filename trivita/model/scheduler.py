import torch
from dataclasses import dataclass

@dataclass
class SchedulerOutput:
    prev_sample: torch.Tensor
    pred_original_sample: torch.Tensor | None = None

class DDPMScheduler:
    def __init__(self, num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, prediction_type="epsilon"):
        self.num_train_timesteps = num_train_timesteps
        self.prediction_type = prediction_type
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps) ** 2
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.timesteps = None

    def set_timesteps(self, num_inference_steps):
        step_ratio = self.num_train_timesteps // num_inference_steps
        self.timesteps = (torch.arange(0, num_inference_steps) * step_ratio).long().flip(0)

    def step(self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor, **kwargs) -> SchedulerOutput:
        t = timestep
        acp = self.alphas_cumprod[t]
        bet = self.betas[t]
        prev_sample = (sample - bet / (1 - acp) ** 0.5 * model_output) / (1 - bet) ** 0.5
        if t > 0:
            noise = torch.randn_like(sample)
            prev_sample = prev_sample + bet ** 0.5 * noise
        return SchedulerOutput(prev_sample=prev_sample)


class DDIMScheduler:
    def __init__(self, num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, prediction_type="epsilon"):
        self.num_train_timesteps = num_train_timesteps
        self.prediction_type = prediction_type
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps) ** 2
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.timesteps = None

    def set_timesteps(self, num_inference_steps):
        step_ratio = self.num_train_timesteps // num_inference_steps
        self.timesteps = (torch.arange(0, num_inference_steps) * step_ratio).long().flip(0)

    def step(self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor, eta=0.0, **kwargs) -> SchedulerOutput:
        t = timestep
        acp = self.alphas_cumprod[t].to(sample.device)
        step_ratio = max(1, self.num_train_timesteps // len(self.timesteps))
        prev_t = t - step_ratio
        acp_prev = self.alphas_cumprod[prev_t].to(sample.device) if prev_t >= 0 else torch.tensor(1.0, device=sample.device)
        if self.prediction_type == "v_prediction":
            pred_original = acp.sqrt() * sample - (1 - acp).sqrt() * model_output
            pred_epsilon = acp.sqrt() * model_output + (1 - acp).sqrt() * sample
        else:
            pred_original = (sample - (1 - acp).sqrt() * model_output) / acp.sqrt()
            pred_epsilon = model_output
        threshold_percentile = kwargs.get("dynamic_threshold_percentile", 0.0)
        if threshold_percentile and threshold_percentile > 0:
            flat = pred_original.detach().abs().flatten(1)
            s = torch.quantile(flat.float(), threshold_percentile, dim=1).to(sample.device, sample.dtype)
            s = torch.maximum(s, torch.ones_like(s)).view(-1, *([1] * (pred_original.ndim - 1)))
            pred_original = pred_original.clamp(-s, s) / s
        variance = eta ** 2 * (1 - acp) * acp_prev / acp
        pred_dir = (1 - acp_prev - variance).clamp(min=0).sqrt() * pred_epsilon
        noise = torch.randn_like(sample) * eta if eta > 0 else 0
        prev_sample = acp_prev.sqrt() * pred_original + pred_dir + noise
        return SchedulerOutput(prev_sample=prev_sample, pred_original_sample=pred_original)
