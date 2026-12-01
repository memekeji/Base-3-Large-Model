import inspect
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from trivita.api.video import encode_mp4
from trivita.model import DDIMScheduler, TernaryVAE, TernaryVideoDiffusion, TernaryVideoUNet
from trivita.model.checkpoint import load_model
from trivita.ternary.layers import TernaryAttention, TernaryLinear
from trivita.training.dataset import VideoFolderDataset
from trivita.training.export_ternary import _copy_float_to_ternary
from trivita.training.train import enable_ternary_qat, main as train, make_betas, training_state
from trivita.training.trainable_model import TrainableUNet
from verify_generation import inspect_mp4


class VideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cls.model = TernaryVideoDiffusion(
            vae=TernaryVAE(base_channels=8),
            unet=TernaryVideoUNet(model_channels=8, channel_mult=(1, 2), num_res_blocks=1,
                                  attention_levels=(1,), cross_attention_dim=8),
        ).eval()

    def test_generate_returns_exact_size_and_seeded_output(self):
        def generate():
            return self.model.generate(torch.zeros(1, 3, 8), height=34, width=48, num_frames=2,
                                       num_inference_steps=2, guidance_scale=2,
                                       generator=torch.Generator().manual_seed(11), progress_bar=False).frames

        first = generate()
        self.assertEqual(first.shape, (1, 2, 3, 34, 48))
        self.assertEqual(first.device.type, "cpu")
        self.assertTrue(torch.isfinite(first).all())
        torch.testing.assert_close(first, generate())

    def test_long_clip_predicts_all_frames_with_bounded_windows(self):
        observed = []
        handle = self.model.unet.register_forward_pre_hook(lambda _, args: observed.append(args[0].shape[1]))
        try:
            settings = dict(height=34, width=48, num_frames=11, num_inference_steps=2,
                            window_frames=4, overlap_frames=2, progress_bar=False)

            def run():
                return self.model.generate_latents(torch.zeros(1, 3, 8), **settings,
                                                   generator=torch.Generator().manual_seed(123))

            latents = run()
            self.assertEqual(tuple(latents.shape[:2]), (1, 11))
            self.assertTrue(torch.isfinite(latents).all())
            torch.testing.assert_close(latents, run())
            self.assertGreater(len(observed), 4)
            self.assertEqual(max(observed), 4)
            frames = self.model.decode_frames(latents, height=34, width=48)
            self.assertTrue(inspect.isgenerator(frames))
            first = next(frames)
            self.assertEqual(first.shape, (1, 3, 34, 48))
            self.assertEqual(first.device.type, "cpu")
            self.assertEqual(sum(1 for _ in frames), 10)
            with self.assertRaises(ValueError):
                self.model.generate_latents(torch.zeros(1, 3, 8), num_frames=11,
                                            window_frames=4, overlap_frames=4, progress_bar=False)
        finally:
            handle.remove()

    def test_attention_eval_matches_reference_with_mask(self):
        attention = TernaryAttention(8, num_heads=2, dropout=0.5).eval()
        x, context = torch.randn(1, 3, 8), torch.randn(1, 4, 8)
        mask = torch.tensor([0., 0., 0., -torch.inf])
        q = attention.to_q(x).reshape(1, 3, 2, 4).transpose(1, 2)
        k, v = (p(context).reshape(1, 4, 2, 4).transpose(1, 2) for p in (attention.to_k, attention.to_v))
        values = ((q @ k.transpose(-2, -1) / 2 + mask).softmax(dim=-1) @ v)
        torch.testing.assert_close(attention(x, context, mask), attention.to_out(values.transpose(1, 2).reshape(1, 3, 8)))

    @unittest.skipUnless(shutil.which("ffmpeg"), "system FFmpeg not installed")
    def test_encode_frame_iterator_preserves_fps_and_cleans_failed_output(self):
        with TemporaryDirectory() as folder:
            path = encode_mp4((torch.full((1, 3, 32, 48), i / 3) for i in range(4)), 24, Path(folder))
            video = inspect_mp4(path)
            self.assertEqual((video["width"], video["height"], video["frames"], video["fps"]), (48, 32, 4, 24))
            self.assertAlmostEqual(video["duration"], 1 / 6)
            changing_size = iter((torch.zeros(1, 3, 32, 48), torch.zeros(1, 3, 32, 46)))
            with self.assertRaises(ValueError):
                encode_mp4(changing_size, 24, Path(folder))
            self.assertEqual(list(Path(folder).iterdir()), [path])

    @unittest.skipUnless(shutil.which("ffmpeg"), "system FFmpeg not installed")
    def test_training_reads_a_fixed_rate_widescreen_clip(self):
        with TemporaryDirectory() as folder:
            source = (torch.full((1, 3, 40, 32), i / 11) for i in range(12))
            encode_mp4(source, 24, Path(folder))
            dataset = VideoFolderDataset(folder, image_size=16, image_width=32, num_frames=4,
                                         clip_fps=12, require_license=False)
            video = dataset[0]["video"]
            self.assertEqual(video.shape, (4, 3, 16, 32))
            torch.testing.assert_close(video.mean((1, 2, 3)).diff(), torch.full((3,), 4 / 11), atol=0.035, rtol=0)
            dataset.num_frames = 8
            with self.assertRaisesRegex(RuntimeError, "too short"):
                dataset[0]

    def test_caption_requirement_checks_every_eligible_video(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.mp4").touch()
            (root / "b.mp4").touch()
            records = [dict(path=name, caption=caption, commercial_use=True, training_allowed=True, license="cc0")
                       for name, caption in (("a.mp4", "A person in a street"), ("b.mp4", " "))]
            manifest = root / "licenses.jsonl"
            manifest.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "b.mp4"):
                VideoFolderDataset(root, require_caption=True)
            self.assertEqual(VideoFolderDataset(root, require_caption=True, max_videos=1).samples[0]["label"],
                             records[0]["caption"])

    def test_stage_keeps_vae_fixed_and_updates_unet(self):
        from verify_reconstruction import measure_reconstruction

        data = [{"video": torch.rand(2, 3, 32, 32) * 2 - 1, "text": "a person walks"}]
        shared = ["train", "--device", "cpu", "--image-size", "32", "--num-frames", "2", "--vae-base-channels", "8",
                  "--model-channels", "8", "--channel-mult", "1,2", "--num-res-blocks", "1", "--text-dim", "8",
                  "--text-layers", "1", "--text-heads", "2", "--max-text-length", "16", "--no-ema"]
        with TemporaryDirectory() as folder, patch("trivita.training.train.VideoFolderDataset", return_value=data):
            vae_dir, diffusion_dir = Path(folder) / "vae", Path(folder) / "diffusion"
            with patch("sys.argv", shared + ["--stage", "vae", "--output-dir", str(vae_dir)]):
                train()
            vae_path = vae_dir / "last.pt"
            vae = torch.load(vae_path, weights_only=True)
            self.assertNotIn("unet", vae)
            with patch("sys.argv", shared + ["--stage", "diffusion", "--vae-checkpoint", str(vae_path),
                                            "--output-dir", str(diffusion_dir)]):
                train()
            diffusion = torch.load(diffusion_dir / "last.pt", weights_only=True)
            self.assertGreater(len(diffusion["optimizer"]["state"]), 0)
            self.assertTrue(all(torch.equal(weight, diffusion["vae"][key]) for key, weight in vae["vae"].items()))
            pipeline, encoder = load_model(diffusion_dir / "last.pt", device="cpu", float_weights=True)
            psnr, frames_count, scale = measure_reconstruction(pipeline.vae, data)
            self.assertGreater(psnr, 0)
            self.assertEqual(frames_count, 2)
            self.assertGreater(scale, 0)
            frames = pipeline.generate(encoder.encode(["a person walks"]), height=32, width=32, num_frames=2,
                                       num_inference_steps=2, guidance_scale=1, progress_bar=False).frames
            self.assertEqual(frames.shape, (1, 2, 3, 32, 32))

    def test_ddim_matches_training_and_seeded_eta(self):
        scheduler = DDIMScheduler(num_train_timesteps=10)
        torch.testing.assert_close(scheduler.betas, make_betas(10, torch.device("cpu")))
        with self.assertRaises(ValueError):
            scheduler.set_timesteps(11)
        scheduler.set_timesteps(2)
        sample = torch.ones(1, 2, 2)
        results = [scheduler.step(torch.zeros_like(sample), 5, sample, eta=.3,
                                  generator=torch.Generator().manual_seed(34)).prev_sample for _ in range(2)]
        torch.testing.assert_close(*results)

    def test_export_rejects_missing_weight_and_wrong_shape(self):
        target = torch.nn.Sequential(TernaryLinear(4, 8))
        for state in ({}, {"0.weight": torch.zeros(8, 5), "0.bias": torch.zeros(8)}):
            with self.assertRaises(ValueError):
                _copy_float_to_ternary(state, target)
        state = _copy_float_to_ternary(torch.nn.Sequential(torch.nn.Linear(4, 8)).state_dict(), target)
        self.assertEqual(state["0.weight_data"].dtype, torch.int8)
        self.assertTrue((state["0.weight_data"].abs() <= 1).all())

    def test_calibrated_export_reduces_weight_error_without_changing_format(self):
        target = torch.nn.Sequential(TernaryLinear(4, 1, bias=False))
        for weight in (torch.tensor([[0.01, 0.3, -1.0, 3.0]]), torch.zeros(1, 4)):
            state = {"0.weight": weight}
            previous = _copy_float_to_ternary(state, target)
            calibrated = _copy_float_to_ternary(state, target, calibrate=True)
            target.load_state_dict(calibrated)
            values = calibrated["0.weight_data"]
            self.assertEqual(values.dtype, torch.int8)
            self.assertTrue((values.abs() <= 1).all())
            self.assertLessEqual((values.float() * calibrated["0.weight_scale_val"] - weight).square().sum(),
                                 (previous["0.weight_data"].float() * previous["0.weight_scale_val"] - weight).square().sum())

    def test_qat_preserves_gradients_and_matches_exported_unet(self):
        trainable = TrainableUNet(model_channels=8, channel_mult=(1, 2), num_res_blocks=1,
                                  attention_levels=(1,), cross_attention_dim=8).eval()
        enable_ternary_qat(trainable)
        converted = self.model.unet
        converted.load_state_dict(_copy_float_to_ternary(training_state(trainable), converted))
        args = (torch.randn(1, 2, 4, 4, 4), torch.tensor([8]), torch.randn(1, 3, 8))
        out = trainable(*args, return_dict=False)
        torch.testing.assert_close(out, converted(*args, return_dict=False), atol=1e-5, rtol=1e-4)
        out.mean().backward()
        grad = trainable.conv_in.parametrizations.weight.original.grad
        self.assertIsNotNone(grad)
        self.assertGreater(grad.abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
