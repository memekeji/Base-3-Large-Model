import shutil
import subprocess
from contextlib import suppress
from itertools import chain
from pathlib import Path
from tempfile import TemporaryFile
from uuid import uuid4

import torch


OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"


def ffmpeg_executable():
    if ffmpeg := shutil.which("ffmpeg"):
        return ffmpeg
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def encode_mp4(frames, fps, output_dir=OUTPUT_DIR):
    frames = iter(frames.unbind(1) if isinstance(frames, torch.Tensor) else frames)
    first = next(frames, None)
    if first is None or first.ndim != 4 or first.shape[:2] != (1, 3):
        raise ValueError("Expected at least one RGB frame with shape [1, 3, H, W]")
    height, width = first.shape[-2:]
    if min(width, height, fps) <= 0 or width % 2 or height % 2:
        raise ValueError("MP4 requires positive even dimensions and a positive frame rate")
    ffmpeg = ffmpeg_executable()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"video_{uuid4().hex}.mp4"
    command = [ffmpeg, "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    try:
        with TemporaryFile() as errors, subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process:
            broken_pipe = False
            try:
                for frame in chain((first,), frames):
                    if frame.shape != first.shape:
                        raise ValueError("Video frame dimensions changed during encoding")
                    rgb = frame[0].mul(255).round_().clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu()
                    process.stdin.write(memoryview(rgb.numpy()))
                process.stdin.close()
            except BrokenPipeError:
                broken_pipe = True
            except BaseException:
                process.kill()
                raise
            finally:
                with suppress(BrokenPipeError):
                    process.stdin.close()
            if process.wait() or broken_pipe:
                errors.seek(0)
                raise RuntimeError(f"MP4 encoding failed: {errors.read().decode(errors='replace').strip()}")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path
