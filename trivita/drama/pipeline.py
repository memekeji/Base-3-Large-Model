import torch, numpy as np, time
from typing import Optional
from dataclasses import dataclass
from tqdm import tqdm
from .script import parse_drama_script
from .composer import DramaComposer

@dataclass
class DramaGenerationConfig:
    height: int = 320
    width: int = 512
    fps: int = 24
    num_inference_steps: int = 25
    guidance_scale: float = 7.5
    seed: Optional[int] = None
    enable_title_card: bool = True
    enable_end_card: bool = True
    enable_color_correction: bool = True
    transition_blend_frames: int = 8

@dataclass
class DramaGenerationResult:
    video_frames: torch.Tensor
    total_frames: int
    duration_seconds: float
    scenes_generated: int
    shots_generated: int
    generation_time_seconds: float

class DramaPipeline:
    def __init__(self, diffusion_model, config=None):
        self.model = diffusion_model
        self.config = config or DramaGenerationConfig()
        self.composer = DramaComposer()

    @torch.no_grad()
    def generate(self, script_text, prompt_embeds=None, negative_prompt_embeds=None, progress_callback=None):
        st = time.time()
        seed = self.config.seed or int(time.time())
        generator = torch.Generator(device=self.model.device).manual_seed(seed)
        script = parse_drama_script(script_text)
        for name, desc in script.characters.items():
            self.composer.register_character(name, desc)
        all_scene_videos = []
        total_shots = sum(len(s.shots) for s in script.scenes)
        if self.config.enable_title_card:
            all_scene_videos.append(self.composer.generate_title_card(script.title, 24, self.config.height, self.config.width))
        shot_counter = 0
        for scene in tqdm(script.scenes, desc="Scenes"):
            scene_prompt = self.composer.build_scene_prompt(scene.description, scene.location, scene.time_of_day, scene.characters, scene.style_prompt or script.global_style)
            scene_frames = []
            for shot in tqdm(scene.shots, desc="  Shots", leave=False):
                shot_gen = torch.Generator(device=self.model.device)
                shot_gen.manual_seed(seed + shot_counter * 1000)
                shot_embeds = prompt_embeds or torch.zeros(1, 1, 768, device=self.model.device)
                nf = min(shot.duration_frames, 32)
                output = self.model.generate(prompt_embeds=shot_embeds, negative_prompt_embeds=negative_prompt_embeds, height=self.config.height, width=self.config.width, num_frames=nf, num_inference_steps=self.config.num_inference_steps, guidance_scale=self.config.guidance_scale, generator=shot_gen, progress_bar=False)
                frames = output.frames.squeeze(0)
                if shot.duration_frames > nf:
                    frames = self._extend(frames, shot.duration_frames)
                scene_frames.append(frames)
                shot_counter += 1
            sv = scene_frames[0]
            for i in range(1, len(scene_frames)):
                sv = self.composer.blend_frames(sv, scene_frames[i], transition_type=scene.shots[i].transition, blend_duration=self.config.transition_blend_frames)
            all_scene_videos.append(sv)
        if self.config.enable_end_card:
            all_scene_videos.append(self.composer.generate_end_card(24, self.config.height, self.config.width))
        final = torch.cat(all_scene_videos, dim=0)
        final = self.composer.add_letterbox(final, 16/9)
        if self.config.enable_color_correction:
            final = self.composer.apply_post_processing(final, True)
        return DramaGenerationResult(video_frames=final.unsqueeze(0), total_frames=final.shape[0], duration_seconds=final.shape[0]/self.config.fps, scenes_generated=len(script.scenes), shots_generated=total_shots, generation_time_seconds=time.time()-st)

    def _extend(self, frames, target):
        T, C, H, W = frames.shape
        if T >= target:
            return frames[:target]
        npf = frames.cpu().numpy()
        oi = np.linspace(0, T-1, T)
        ni = np.linspace(0, T-1, target)
        ext = np.zeros((target, C, H, W), dtype=npf.dtype)
        for c in range(C):
            for h in range(H):
                for w in range(W):
                    ext[:, c, h, w] = np.interp(ni, oi, npf[:, c, h, w])
        return torch.from_numpy(ext).to(frames.device)
