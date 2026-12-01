import os
from array import array
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unicodedata import name as unicode_name
import wave

import sherpa_onnx

from .video import ffmpeg_executable


AMBIENCE = Path(__file__).resolve().parents[2] / 'data' / 'open_audio' / 'ambience'
KOKORO = Path(__file__).resolve().parents[2] / 'checkpoints_audio' / 'kokoro-int8-multi-lang-v1_1'
SCENES = {
    'train': r'\b(train|locomotive|railway)\b',
    'rain': r'\b(rain|rainy|thunderstorm|downpour)\b',
    'water': r'\b(canal|creek|river|waterfall|stream)\b',
    'forest': r'\b(forest|woodland|birds|birdsong)\b',
    'traffic': r'\b(traffic|street|intersection)\b',
}


def scene_sound(prompt):
    # ponytail: keyword matching covers the installed library, not acoustic events or full prompt semantics.
    if re.search(r'\b(silent|silence|soundless|no sound)\b', prompt, re.I):
        return None
    return next((scene for scene, pattern in SCENES.items() if re.search(pattern, prompt, re.I)), None)


def synthesize_dialogue(text, path):
    if not text.strip():
        raise ValueError('Dialogue must not be blank')
    audio = _kokoro_tts().generate(text, sid=3 if any(
        unicode_name(char, '').startswith('CJK ') for char in text) else 0)
    samples = array('h', (round(max(-1.0, min(1.0, float(sample))) * 32767) for sample in audio.samples))
    if samples.itemsize != 2:
        raise RuntimeError('Unsupported 16-bit WAV sample format')
    if sys.byteorder != 'little':
        samples.byteswap()
    with wave.open(str(path), 'wb') as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(audio.sample_rate)
        output.writeframes(samples.tobytes())


@lru_cache(maxsize=1)
def _kokoro_tts():
    required = ('model.int8.onnx', 'voices.bin', 'tokens.txt', 'lexicon-us-en.txt', 'lexicon-zh.txt')
    missing = [name for name in required if not (KOKORO / name).is_file()]
    if missing:
        raise RuntimeError(f'Kokoro model files are missing: {", ".join(missing)}')
    kokoro = sherpa_onnx.OfflineTtsKokoroModelConfig(
        model=str(KOKORO / 'model.int8.onnx'), voices=str(KOKORO / 'voices.bin'),
        tokens=str(KOKORO / 'tokens.txt'),
        lexicon=','.join(str(KOKORO / name) for name in ('lexicon-us-en.txt', 'lexicon-zh.txt')),
    )
    config = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=kokoro, num_threads=4, provider='cpu'))
    if not config.validate():
        raise RuntimeError('Invalid Kokoro TTS configuration')
    return sherpa_onnx.OfflineTts(config)


def dialogue_speed(voice, duration):
    with wave.open(str(voice)) as clip:
        length = clip.getnframes() / clip.getframerate()
    if length <= 0:
        raise RuntimeError('TTS returned empty audio')
    speed = max(1.0, length / (duration - 0.4))
    if speed > 1.35:
        raise ValueError('Dialogue is too long for the clip')
    return speed


def mux_audio(video, ambience, voice, duration):
    if not ambience and not voice:
        return
    command = [ffmpeg_executable(), '-nostdin', '-v', 'error', '-i', str(video)]
    tracks = []
    if ambience:
        command += ['-stream_loop', '-1', '-i', str(ambience)]
        gain = '0.18' if voice else '0.65'
        tracks.append(f'[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=duration={duration},'
                      f'volume={gain},afade=d=0.15,afade=t=out:st={max(0, duration - 0.25)}:d=0.25[ambient]')
    if voice:
        command += ['-i', str(voice)]
        tracks.append(f'[{2 if ambience else 1}:a]aresample=48000,aformat=channel_layouts=stereo,'
                      f'atempo={dialogue_speed(voice, duration):.6f},adelay=150:all=1[voice]')
    sources = ('[ambient]' if ambience else '') + ('[voice]' if voice else '')
    mix = 'amix=inputs=2:duration=longest:normalize=0,' if ambience and voice else ''
    tracks.append(f'{sources}{mix}apad,atrim=duration={duration}[sound]')
    with TemporaryDirectory(dir=video.parent) as folder:
        output = Path(folder) / 'mixed.mp4'
        subprocess.run([*command, '-filter_complex', ';'.join(tracks), '-map', '0:v:0', '-map', '[sound]',
                        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', str(output)],
                       check=True, capture_output=True, timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        output.replace(video)
