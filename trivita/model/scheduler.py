from dataclasses import dataclass

import torch


def make_betas(n, device=None, beta_start=0.00085, beta_end=0.012):
    return torch.linspace(beta_start, beta_end, n, device=device, dtype=torch.float32)


@dataclass
class SchedulerOutput:
    prev_sample: torch.Tensor
    pred_original_sample: torch.Tensor


class DDIMScheduler:
    def __init__(self, num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, prediction_type="epsilon"):
        if num_train_timesteps < 1 or prediction_type not in {"epsilon", "v_prediction"}:
            raise ValueError("Invalid diffusion schedule")
        self.num_train_timesteps = num_train_timesteps
        self.prediction_type = prediction_type
        self.betas = make_betas(num_train_timesteps, beta_start=beta_start, beta_end=beta_end)
        self.alphas_cumprod = (1 - self.betas).cumprod(0)

    def set_timesteps(self, num_inference_steps):
        if not 1 <= num_inference_steps <= self.num_train_timesteps:
            raise ValueError("Inference steps must be within the training schedule")
        self.step_ratio = self.num_train_timesteps // num_inference_steps
        self.timesteps = torch.arange(num_inference_steps - 1, -1, -1) * self.step_ratio

    def step(self, model_output, timestep, sample, eta=0.0, dynamic_threshold_percentile=0.0, generator=None):
        dtype = sample.dtype
        sample, model_output = sample.float(), model_output.float()
        t_prev = timestep - self.step_ratio
        alpha = self.alphas_cumprod[timestep].to(sample.device)
        alpha_prev = self.alphas_cumprod[t_prev].to(sample.device) if t_prev >= 0 else sample.new_tensor(1.)
        a, b = alpha.sqrt(), (1 - alpha).sqrt()
        if self.prediction_type == "v_prediction":
            original = a * sample - b * model_output
            epsilon = a * model_output + b * sample
        else:
            original = (sample - b * model_output) / a
            epsilon = model_output
        if dynamic_threshold_percentile > 0:
            # ponytail: exact quantile sorts each sample; use an approximate percentile if profiling warrants it.
            scale = torch.quantile(original.abs().flatten(1), dynamic_threshold_percentile, dim=1)
            scale = scale.clamp_min(1).view(-1, *([1] * (original.ndim - 1)))
            original = original.clamp(-scale, scale) / scale
        variance = eta ** 2 * (1 - alpha_prev) / (1 - alpha) * (1 - alpha / alpha_prev)
        previous = alpha_prev.sqrt() * original + (1 - alpha_prev - variance).clamp_min(0).sqrt() * epsilon
        if eta > 0 and t_prev >= 0:
            noise = torch.randn(sample.shape, device=sample.device, generator=generator)
            previous = previous + variance.clamp_min(0).sqrt() * noise
        return SchedulerOutput(previous.to(dtype), original.to(dtype))
