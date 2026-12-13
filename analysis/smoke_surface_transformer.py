"""Laboratory-only model correctness and GPU training-step smoke check."""
import argparse
import json
import platform
import socket
import time
from pathlib import Path

import torch
from surface_transformer import SurfaceTransformer, PRESETS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Run numerical checks on the laboratory Linux host')
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for name in PRESETS:
        torch.manual_seed(7)
        model = SurfaceTransformer(name).cuda()
        audio = torch.randn(128, 64, 298, device='cuda')
        accel = torch.randn(128, 600, 4, device='cuda')
        tabular = torch.randn(128, 108, device='cuda')
        target = torch.arange(128, device='cuda') % 7
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        times = []
        for step in range(13):
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(audio, accel, tabular)
            loss = torch.nn.functional.cross_entropy(logits, target)
            loss.backward()
            assert logits.shape == (128, 7) and torch.isfinite(logits).all()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            gradient = float(model.blocks[0].attention.qkv.weight.grad.abs().sum())
            assert gradient > 0
            optimizer.step()
            torch.cuda.synchronize()
            if step >= 3:
                times.append(time.perf_counter() - start)
        model.eval()
        with torch.no_grad():
            before = model(audio[:2], accel[:2], tabular[:2])
            audio[:2, 3] += 3
            tabular[:2, 3] += 3
            delta = float((model(audio[:2], accel[:2], tabular[:2]) - before).abs().max())
        assert delta > 0
        row = dict(preset=name, parameters=model.learned_parameter_count(),
                   qkv_gradient_l1=gradient, input_perturbation_max_logit_change=delta,
                   gpu_training_step_batch128_mean_seconds=sum(times) / len(times), status='passed')
        rows.append(row)
        print(json.dumps(row), flush=True)
        del model, optimizer, audio, accel, tabular, logits, loss
        torch.cuda.empty_cache()
    result = dict(hostname=socket.gethostname(), torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), cudnn_enabled=False, tf32=False,
                  precision='FP32', device_latency_is_not_phone_latency=True, models=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
