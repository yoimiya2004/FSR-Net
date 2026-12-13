"""Zero-overhead Model Soup utility for averaging FSR-Net EMA checkpoints."""
import argparse
from pathlib import Path
from typing import List

import torch

from basicsr.utils.dehaze_util import extract_state_dict


def average_state_dicts(state_dicts: List[dict], weights: List[float]) -> dict:
    ref_keys = set(state_dicts[0].keys())
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if set(sd.keys()) != ref_keys:
            raise KeyError(f'Checkpoint {idx} key set mismatch with checkpoint 0')

    total_w = float(sum(weights))
    if total_w <= 0:
        raise ValueError(f'Sum of weights must be positive, got {total_w}')
    norm_weights = [float(w) / total_w for w in weights]

    out_sd = {}
    for k, v0 in state_dicts[0].items():
        for idx, sd in enumerate(state_dicts[1:], start=1):
            if sd[k].shape != v0.shape:
                raise ValueError(f'Shape mismatch on {k}: {v0.shape} vs ckpt {idx} {sd[k].shape}')
        if torch.is_floating_point(v0):
            acc = torch.zeros_like(v0, dtype=torch.float32)
            for w, sd in zip(norm_weights, state_dicts):
                acc.add_(sd[k].detach().float(), alpha=w)
            out_sd[k] = acc.to(dtype=v0.dtype)
        else:
            out_sd[k] = v0.clone()
    return out_sd


def main():
    p = argparse.ArgumentParser(description='Average multiple FSR-Net checkpoints (Model Soup)')
    p.add_argument('--ckpts', nargs='+', type=Path, required=True, help='Input checkpoint paths')
    p.add_argument('--weights', nargs='+', type=float, default=None, help='Optional blend weights (normalized automatically)')
    p.add_argument('-o', '--output', type=Path, required=True, help='Output averaged checkpoint path')
    args = p.parse_args()

    weights = args.weights if args.weights is not None else [1.0 / len(args.ckpts)] * len(args.ckpts)
    if len(weights) != len(args.ckpts):
        raise ValueError(f'Number of weights ({len(weights)}) must match --ckpts ({len(args.ckpts)})')

    sds = []
    for ck_path in args.ckpts:
        ckpt = torch.load(ck_path, map_location='cpu', weights_only=False)
        sds.append(extract_state_dict(ckpt))

    out_sd = average_state_dicts(sds, weights)
    total_w = float(sum(weights))
    norm_w = [float(w) / total_w for w in weights]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + '.tmp')
    torch.save({
        'ema': out_sd,
        'model': out_sd,
        'arch': 'FSRNet',
        'soup_sources': [str(c) for c in args.ckpts],
        'soup_weights': norm_w,
    }, tmp)
    tmp.replace(args.output)
    print(f'Saved Model Soup checkpoint ({len(out_sd)} tensors) -> {args.output}')


if __name__ == '__main__':
    main()
