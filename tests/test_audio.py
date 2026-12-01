import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from trivita.api.audio import scene_sound, mux_audio, synthesize_dialogue


class AudioTests(unittest.TestCase):
    def test_dialogue_uses_local_kokoro_24khz_audio(self):
        with TemporaryDirectory() as tmp:
            for index, text in enumerate(('你好，我们开始生成视频。', 'Hello, we are generating the video now.')):
                path = Path(tmp) / f'voice-{index}.wav'
                synthesize_dialogue(text, path)
                with wave.open(str(path)) as clip:
                    self.assertEqual(clip.getframerate(), 24000)
                    self.assertEqual(clip.getnchannels(), 1)
                    self.assertGreater(clip.getnframes(), 0)

    def test_ambient_selection_is_specific_and_abstains(self):
        self.assertEqual(scene_sound('stone bridge over a flowing canal in a town'), 'water')
        self.assertEqual(scene_sound('a forest trail'), 'forest')
        self.assertIsNone(scene_sound('a person painting a portrait'))
        self.assertIsNone(scene_sound('a forest in total silence'))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
    def test_mux_keeps_video_and_includes_audible_track(self):
        with TemporaryDirectory() as tmp:
            video, sound = Path(tmp) / 'clip.mp4', Path(tmp) / 'voice.wav'
            for source, duration, flags, path in (
                ('color=s=64x48:r=24', '1', ['-c:v', 'libx264'], video),
                ('sine=frequency=440', '0.4', [], sound),
            ):
                subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', source, '-t', duration, *flags, str(path)], check=True)
            mux_audio(video, sound, sound, 1)
            result = subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(video)])
            v, a = json.loads(result)['streams']
            self.assertEqual((v['codec_name'], v['nb_frames'], a['codec_name']), ('h264', '24', 'aac'))
            self.assertAlmostEqual(float(a['duration']), 1, places=2)
            pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(video), '-map', '0:a', '-f', 's16le', '-'])
            self.assertTrue(any(pcm))
