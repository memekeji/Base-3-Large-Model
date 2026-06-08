from dataclasses import dataclass, field
from typing import List, Dict
import re

@dataclass
class Shot:
    shot_id: str
    shot_number: int
    description: str
    prompt: str
    negative_prompt: str = ""
    duration_frames: int = 48
    camera_motion: str = "static"
    transition: str = "cut"
    character_ids: List[str] = field(default_factory=list)

@dataclass
class Scene:
    scene_id: str
    scene_number: int
    location: str
    time_of_day: str
    description: str
    shots: List[Shot] = field(default_factory=list)
    characters: List[str] = field(default_factory=list)
    style_prompt: str = ""

@dataclass
class DramaScript:
    title: str
    genre: str
    description: str
    total_scenes: int
    scenes: List[Scene] = field(default_factory=list)
    global_style: str = "cinematic, high quality, 4K"
    characters: Dict[str, str] = field(default_factory=dict)

def parse_drama_script(script_text: str) -> DramaScript:
    lines = script_text.strip().split("\n")
    drama = DramaScript(title="未命名短剧", genre="剧情", description="", total_scenes=0)
    current_scene = None
    character_section = False
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("剧名:") or line.startswith("标题:"):
            drama.title = line.split(":", 1)[1].strip()
        elif line.startswith("类型:") or line.startswith("Genre:"):
            drama.genre = line.split(":", 1)[1].strip()
        elif line.startswith("描述:") or line.startswith("概要:"):
            drama.description = line.split(":", 1)[1].strip()
        elif line.startswith("[角色]") or line.startswith("[角色设定]"):
            character_section = True
        elif character_section:
            if ":" in line and not line.startswith("["):
                name, desc = line.split(":", 1)
                drama.characters[name.strip()] = desc.strip()
            elif line.startswith("[") and line.endswith("]"):
                character_section = False
        else:
            scene_match = re.match(r"\[场景(\d+)\]\s*(.*?)(?:[-—]\s*(.+))?$", line, re.IGNORECASE)
            if scene_match:
                sn = int(scene_match.group(1))
                loc = scene_match.group(2).strip() if scene_match.group(2) else "Unknown"
                extra = scene_match.group(3) or ""
                tod = "白天"
                if any(w in extra for w in ["夜", "晚"]):
                    tod = "夜晚"
                elif any(w in extra for w in ["黄昏", "傍晚"]):
                    tod = "黄昏"
                elif any(w in extra for w in ["晨", "早"]):
                    tod = "早晨"
                elif "下午" in extra:
                    tod = "下午"
                current_scene = Scene(scene_id=f"scene_{sn}", scene_number=sn, location=loc, time_of_day=tod, description="")
                drama.scenes.append(current_scene)
            elif current_scene and line.startswith("描述:"):
                current_scene.description = line.split(":", 1)[1].strip()
            else:
                shot_match = re.match(r"镜头(\d+)\s*[\(（](.*?)[\)）]?\s*[:：]?\s*(.*)$", line)
                if shot_match and current_scene:
                    shot_num = int(shot_match.group(1))
                    camera = shot_match.group(2) or "static"
                    desc = shot_match.group(3) or ""
                    camera_map = {"推镜":"push_in","推":"push_in","拉镜":"pull_out","拉":"pull_out","摇镜":"pan","摇":"pan","移镜":"track","移":"track","跟镜":"follow","跟":"follow","特写":"close_up","中景":"medium_shot","全景":"wide_shot","远景":"extreme_wide","俯拍":"overhead","仰拍":"low_angle"}
                    cm = camera_map.get(camera, camera.lower())
                    prompt = _build_shot_prompt(drama, current_scene, desc, cm)
                    shot = Shot(shot_id=f"{current_scene.scene_id}_shot_{shot_num}", shot_number=shot_num, description=desc, prompt=prompt, negative_prompt=_default_neg(), camera_motion=cm, transition="cut" if shot_num == 1 else "dissolve", character_ids=list(drama.characters.keys()))
                    current_scene.shots.append(shot)
    drama.total_scenes = len(drama.scenes)
    return drama

def _build_shot_prompt(drama, scene, shot_desc, camera_motion):
    parts = [drama.global_style]
    if drama.genre:
        parts.append(f"{drama.genre} style")
    parts.append(f"Location: {scene.location}, {scene.time_of_day}")
    if scene.description:
        parts.append(f"Scene: {scene.description}")
    if shot_desc:
        parts.append(f"Shot: {shot_desc}")
    parts.append(f"Camera: {camera_motion}")
    for name, desc in drama.characters.items():
        parts.append(f"{name}: {desc}")
    return ", ".join(filter(None, parts))

def _default_neg():
    return "blurry, low quality, distorted, deformed, watermark, text, logo, jpeg artifacts"
