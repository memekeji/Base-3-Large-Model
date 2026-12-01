"""Fit LTX ternary FFN projections to sampled floating-point teacher activations."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from reference_hd10 import (
    BASE_WEIGHTS, ROOT, STUDENT_FORMAT, main as run_reference, projection_indices, sha256_file,
    ternary_projection_state,
)


def fit_projection(weight, features, targets, *, steps):
    weight = weight.detach().float()
    master = weight.clone().requires_grad_()
    codes, initial = ternary_projection_state(weight)
    threshold = weight.abs().mean(1, keepdim=True) * 0.75
    baseline = codes, initial.to(features.dtype)

    def loss(state):
        data, scale = state
        predicted = F.linear(features, data.to(features.dtype) * scale)
        return (predicted.float() - targets.float()).square().mean().item()

    before = best = loss(baseline)
    best_state = baseline
    with torch.no_grad():
        projected = F.linear(features, codes.to(features.dtype)).float()
        scale = ((projected * targets.float()).sum(0) / projected.square().sum(0).clamp_min(1e-12))
        scale = (scale[:, None] / initial.clamp_min(1e-12)).clamp(0.25, 4).log().requires_grad_()
    opt = torch.optim.Adam([{"params": [master], "lr": weight.abs().mean().item() * 0.03},
                            {"params": [scale], "lr": 0.02}])
    generator = torch.Generator(device=features.device).manual_seed(21)
    for step in range(steps + 1):
        if step:
            value = master.detach()
            codes = (value.sign() * (value.abs() > threshold)).to(torch.int8)
        magnitude = initial * scale.clamp(-1.3863, 1.3863).exp()
        if step % 8 == 0 or step == steps:
            with torch.no_grad():
                state = (codes, magnitude.to(features.dtype))
                error = loss(state)
                if error < best:
                    best, best_state = error, state
        if step == steps:
            break
        batch = torch.randint(len(features), (min(64, len(features)),), generator=generator, device=features.device)
        quantized = codes * magnitude + (master - master.detach())
        predicted = F.linear(features[batch], quantized.to(features.dtype))
        opt.zero_grad(set_to_none=True)
        F.mse_loss(predicted.float(), targets[batch].float()).backward()
        opt.step()

    return (before, best), dict(zip(("weight_data", "scale"), (tensor.detach().cpu() for tensor in best_state)))


def collect(prompts, count, weights=None):
    records = defaultdict(list)

    def capture(index):
        def hook(layer, args, output):
            x = args[0].flatten(0, -2)
            y = output.flatten(0, -2)
            size = min(len(x), 32)
            rows = (torch.arange(size, device=x.device) * len(x) // size + 37 * len(records[index])) % len(x)
            target = y[rows]
            if layer.bias is not None:
                target = target.float() - layer.bias.float()
            records[index].append((x[rows].cpu(), target.cpu()))
        return hook

    def setup(transformer):
        for index in projection_indices(len(transformer.transformer_blocks), count):
            layer = transformer.transformer_blocks[index].ff.net[2]
            if weights is not None:
                weights.setdefault(index, layer.weight.detach().cpu())
            layer.register_forward_hook(capture(index))

    for seed, prompt in prompts:
        print(f"Teacher trajectory {seed}: {prompt}", flush=True)
        run_reference(["--prompt", prompt, "--seed", str(seed), "--width", "640", "--height", "352",
                       "--frames", "49", "--ternary-blocks", "0"], collect_teacher=setup)
    return {index: tuple(torch.cat(parts) for parts in zip(*samples)) for index, samples in records.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-prompt", action="append", required=True)
    parser.add_argument("--validation-prompt", required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--blocks", type=int, choices=range(1, 29), default=12)
    parser.add_argument("--output", type=Path, default=ROOT / "student_12.pt")
    args = parser.parse_args()
    train_prompts = [prompt.strip() for prompt in args.train_prompt]
    validation = args.validation_prompt.strip()
    if not all(train_prompts) or not validation or validation.casefold() in {p.casefold() for p in train_prompts} or args.steps < 1:
        parser.error("Provide nonblank separate training/validation prompts and positive steps")
    if args.output.exists() or args.output.suffix != ".pt":
        parser.error("Use a new .pt output path")

    weights = {}
    train = collect(enumerate(train_prompts, 810), args.blocks, weights)
    held_out = collect([(920, validation)], args.blocks)
    if set(weights) != set(train) or set(weights) != set(held_out) or not weights:
        raise RuntimeError("Teacher did not produce all requested activation samples")

    # ponytail: independent projection fits avoid a full teacher/student training pass on the GPU.
    projections, errors = {}, {}
    for index, weight in weights.items():
        x, y = (tensor.cuda() for tensor in train[index])
        stats, state = fit_projection(weight.cuda(), x, y, steps=args.steps)
        px, py = (tensor.cuda() for tensor in held_out[index])
        baseline, scale = ternary_projection_state(weight.float().cuda())
        before = (F.linear(px, baseline.to(px.dtype) * scale.to(px.dtype)).float() - py.float()).square().mean().item()
        after = (
            F.linear(px, state["weight_data"].to(px) * state["scale"].to(px)).float() - py.float()
        ).square().mean().item()
        projections[index] = state
        errors[index] = (*stats, before, after)
        print(f"Block {index}: train {stats[0]:.5g} -> {stats[1]:.5g}; held-out {before:.5g} -> {after:.5g}", flush=True)
    if not sum(e[3] for e in errors.values()) < sum(e[2] for e in errors.values()):
        raise RuntimeError("No aggregate held-out projection improvement; not exporting")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save({"format": STUDENT_FORMAT, "base_sha256": sha256_file(BASE_WEIGHTS), "projections": projections,
                "training_prompts": train_prompts, "validation_prompt": validation, "steps": args.steps,
                "projection_mse": errors}, temporary)
    temporary.rename(args.output)
    print(f"Saved LTX-derived student: {args.output}", flush=True)


if __name__ == "__main__":
    main()
