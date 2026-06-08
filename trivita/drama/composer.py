import torch
from typing import Dict

class DramaComposer:
    def __init__(self):
        self.characters: Dict[str, str] = {}

    def register_character(self, name, description):
        self.characters[name] = description

    def get_character_prompt(self, name):
        if name in self.characters:
            return f"{name}: {self.characters[name]}, consistent appearance"
        return name

    def build_scene_prompt(self, scene_description, location, time_of_day, characters, style=""):
        parts = [f"{location}, {time_of_day}", scene_description, style]
        for name in characters:
            if name in self.characters:
                parts.append(self.get_character_prompt(name))
        parts.append("cinematic lighting, professional cinematography")
        return ", ".join(filter(None, parts))

    def blend_frames(self, prev, nxt, transition_type="dissolve", blend_duration=8):
        if transition_type == "cut" or blend_duration <= 0:
            return torch.cat([prev, nxt], dim=0)
        Tp, C, H, W = prev.shape
        Tn = nxt.shape[0]
        ov = min(blend_duration, Tp, Tn)
        result = [prev[:Tp-ov]]
        for t in range(ov):
            a = t / ov
            result.append(((1-a)*prev[Tp-ov+t] + a*nxt[t]).unsqueeze(0))
        result.append(nxt[ov:])
        return torch.cat(result, dim=0)

    def apply_post_processing(self, frames, color_correction=True):
        p = frames.clone()
        if color_correction:
            m = p.mean(dim=(0,2,3), keepdim=True)
            tgt = torch.tensor([0.45]*3, device=frames.device).view(1,3,1,1)
            p = (p + (tgt-m)*0.3).clamp(0,1)
            pm = p.mean(dim=(0,2,3), keepdim=True)
            p = ((p-pm)*1.05+pm).clamp(0,1)
        return p

    def add_letterbox(self, frames, target_aspect_ratio=16/9):
        T, C, H, W = frames.shape
        cur = W/H
        if abs(cur-target_aspect_ratio) < 0.01:
            return frames
        if cur > target_aspect_ratio:
            nw = int(H*target_aspect_ratio)
            crop = (W-nw)//2
            return frames[:,:,:,crop:crop+nw]
        else:
            nh = int(W/target_aspect_ratio)
            crop = (H-nh)//2
            return frames[:,:,crop:crop+nh,:]

    def generate_title_card(self, title="", num_frames=24, height=320, width=512):
        return torch.zeros(num_frames, 3, height, width)

    def generate_end_card(self, num_frames=24, height=320, width=512):
        return torch.zeros(num_frames, 3, height, width)
