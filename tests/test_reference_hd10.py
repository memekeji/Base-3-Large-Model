import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
from fastapi import HTTPException

import serve_video
from reference_hd10 import TernaryProjection, feed_forward_chunk, latent_cache_key, padded_shape, require_video_spec, upsample_once
from train_ltx_student import fit_projection


class ReferenceHDTests(unittest.TestCase):
    def test_info_reports_ltx_cuda_device(self):
        with (patch.object(serve_video, "ltx_workbench_enabled", True),
              patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_device_name", return_value="Test GPU")):
            info = asyncio.run(serve_video.info())
        self.assertEqual(info["device"], "Test GPU")

    def test_workbench_uses_float_ltx_quality_baseline(self):
        with TemporaryDirectory() as folder:
            output_dir = Path(folder)
            command_seen = []

            def run(command, **kwargs):
                command_seen.append(command)
                result = Path(command[command.index("--result-json") + 1])
                name = "baseline.mp4"
                (output_dir / name).touch()
                result.write_text(json.dumps({"filename": name}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with (patch.object(serve_video, "ltx_workbench_enabled", True),
                  patch.object(serve_video, "OUTPUT_DIR", output_dir),
                  patch.object(serve_video.subprocess, "run", side_effect=run)):
                serve_video.run_student("A test scene", 42)

            command = command_seen[0]
            self.assertIn("--ternary-blocks", command)
            self.assertEqual(command[command.index("--ternary-blocks") + 1], "0")
            self.assertNotIn("--student", command)
        self.assertIn("LTX \u6d6e\u70b9\u753b\u8d28\u57fa\u7ebf", serve_video.HTML)

    def test_workbench_does_not_offer_the_unvalidated_trivita_generator(self):
        self.assertNotIn('value="trivita"', serve_video.HTML)

    def test_student_endpoint_rejects_blank_or_busy_request_without_launching(self):
        with patch.object(serve_video, "ltx_workbench_enabled", True), patch.object(serve_video, "run_student") as run:
            with self.assertRaises(HTTPException) as exc:
                serve_video.generate_student(serve_video.StudentRequest(prompt="   "))
            self.assertEqual(exc.exception.status_code, 422)
            with serve_video.gpu_lock, self.assertRaises(HTTPException) as exc:
                serve_video.generate_student(serve_video.StudentRequest(prompt="a lake"))
            self.assertEqual(exc.exception.status_code, 409)
            run.assert_not_called()

    def test_student_endpoint_explains_unsupported_chinese_prompt(self):
        with patch.object(serve_video, "ltx_workbench_enabled", True), patch.object(serve_video, "run_student") as run:
            with self.assertRaises(HTTPException) as exc:
                serve_video.generate_student(serve_video.StudentRequest(prompt="小桥流水人家"))
            self.assertEqual(exc.exception.status_code, 422)
            self.assertIn("英文", exc.exception.detail)
            run.assert_not_called()

    def test_student_workbench_rejects_legacy_route(self):
        with patch.object(serve_video, "ltx_workbench_enabled", True), self.assertRaises(HTTPException) as exc:
            serve_video.generate()
        self.assertEqual(exc.exception.status_code, 410)

    def test_student_result_reports_the_submitted_prompt_and_seed(self):
        with patch.object(serve_video, "ltx_workbench_enabled", True), patch.object(serve_video, "run_student", return_value={}) as run:
            result = serve_video.generate_student(serve_video.StudentRequest(prompt="  A stone bridge.  ", seed=123))
            run.assert_called_once_with("A stone bridge.", 123)
            self.assertEqual(result, {"prompt": "A stone bridge.", "seed": 123, "audio": {"scene": None, "dialogue": False}})

    def test_student_fits_teacher_and_reloads_exported_ternary_weights(self):
        teacher = torch.nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            teacher.weight.copy_(torch.tensor([[0.9, 0.7, 0.2, 0.0], [0.5, 1.0, 0.0, 0.1]]))
        features = torch.tensor([[3., 0., 0., 0.], [0., 0.6, 0., 0.]]).repeat(16, 1)
        targets = teacher(features).detach()
        baseline = TernaryProjection(teacher)
        stats, state = fit_projection(teacher.weight, features, targets, steps=24)
        self.assertLess(stats[1], stats[0])
        student = TernaryProjection(teacher, state)
        self.assertLess((student(features) - targets).square().mean(), (baseline(features) - targets).square().mean())
        self.assertEqual(student.weight_data.dtype, torch.int8)
        with self.assertRaisesRegex(ValueError, "ternary"):
            TernaryProjection(teacher, state | {"weight_data": torch.full_like(student.weight_data, 2)})

    def test_chunk_divides_both_denoising_passes(self):
        self.assertEqual(padded_shape(1280, 720, 240), (1280, 768, 241))
        for width, height, frames in (padded_shape(1280, 720, 240), padded_shape(832, 480, 129)):
            chunk = feed_forward_chunk(width, height, frames, 4096)
            coarse = (width // 64) * (height // 64) * ((frames - 1) // 8 + 1)
            self.assertLessEqual(chunk, 4096)
            self.assertEqual(coarse % chunk, 0)
            self.assertEqual(coarse * 4 % chunk, 0)
        self.assertIsNone(feed_forward_chunk(1280, 768, 241, 0))

    def test_cache_separates_numerical_profiles(self):
        profile = dict(prompt="lake", shape=(1280, 768, 241), seed=42, ternary_blocks=12,
                       text_cpu=True, chunk=3720, source="model-checkpoint")
        key = latent_cache_key(**profile)
        self.assertEqual(key, latent_cache_key(**profile))
        for field, value in (("seed", 43), ("ternary_blocks", 28), ("text_cpu", False), ("chunk", None), ("source", "new-weights")):
            self.assertNotEqual(key, latent_cache_key(**(profile | {field: value})))

    def test_requires_exact_hd10_dimensions_frame_count_and_fps(self):
        result = dict(width=1280, height=720, frames=240, fps=24)
        require_video_spec(result, 1280, 720, 240)
        for field, value in (("height", 736), ("frames", 241), ("fps", 23.976)):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                require_video_spec(result | {field: value}, 1280, 720, 240)

    def test_upsampler_returns_to_cpu_even_when_inference_fails(self):
        model = Mock()
        latents = Mock(device="cuda")
        compute = Mock(side_effect=RuntimeError("out of memory"))
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            upsample_once(compute, model, latents)
        self.assertEqual(model.method_calls, [call.to("cuda"), call.cpu()])
        compute.assert_called_once_with(model, latents)
