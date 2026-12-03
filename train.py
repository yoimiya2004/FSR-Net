"""Unified, dataset-agnostic training script for FSR-Net."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from basicsr.archs.fsrnet_arch import FSRNet
from basicsr.losses.fsr_loss import FSRCompositeLoss
from basicsr.utils.dehaze_util import compute_metrics_u8, discover_pairs, extract_state_dict, load_rgb_uint8

PRESETS: Dict[str, dict] = {
    'custom': {},
    'reside6k': {
        'crop_size': '256x256',
        'total_steps': 300000,
        'batch_size': 16,
        'micro_batch': 8,
        'lr': 3e-4,
        'min_lr': 1e-6,
        'warmup_steps': 2000,
        'mixup_prob': 0.25,
    },
    'haze4k': {
        'crop_size': '256x256',
        'polish_start_step': 170000,
        'polish_crop_sizes': '400x400,480x640',
        'total_steps': 200000,
        'batch_size': 16,
        'micro_batch': 4,
        'lr': 3e-4,
        'min_lr': 1e-6,
        'warmup_steps': 2000,
        'mixup_prob': 0.20,
    },
    'ohaze': {
        'crop_size': '384x384',
        'resize_to': '1600,1200',
        'total_steps': 24000,
        'batch_size': 8,
        'micro_batch': 2,
        'lr': 2e-4,
        'min_lr': 1e-6,
        'warmup_steps': 500,
        'mixup_prob': 0.20,
    },
    'nhhaze': {
        'crop_size': '384x384',
        'total_steps': 24000,
        'batch_size': 8,
        'micro_batch': 2,
        'lr': 2e-4,
        'min_lr': 1e-6,
        'warmup_steps': 500,
        'mixup_prob': 0.20,
    },
}


def parse_hw(spec: str) -> Tuple[int, int]:
    parts = spec.lower().replace('*', 'x').replace(',', 'x').split('x')
    if len(parts) == 1:
        v = int(parts[0])
        return v, v
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    raise ValueError(f'Invalid crop size specification: {spec}')


def parse_wh(spec: str) -> Optional[Tuple[int, int]]:
    if not spec:
        return None
    parts = spec.lower().replace('x', ',').split(',')
    if len(parts) != 2:
        raise ValueError(f'Expected W,H for --resize-to, got: {spec}')
    return int(parts[0]), int(parts[1])


def crop_or_pad_pair(lq: np.ndarray, gt: np.ndarray, crop_h: int, crop_w: int) -> Tuple[np.ndarray, np.ndarray]:
    h, w = lq.shape[:2]
    if h < crop_h or w < crop_w:
        pad_h = max(crop_h - h, 0)
        pad_w = max(crop_w - w, 0)
        lq = np.pad(lq, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        gt = np.pad(gt, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        h, w = lq.shape[:2]

    if h == crop_h and w == crop_w:
        return lq, gt

    top = random.randint(0, h - crop_h)
    left = random.randint(0, w - crop_w)
    return lq[top:top + crop_h, left:left + crop_w], gt[top:top + crop_h, left:left + crop_w]


def augment_pair(lq: np.ndarray, gt: np.ndarray, allow_rot90: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        lq = np.ascontiguousarray(lq[:, ::-1])
        gt = np.ascontiguousarray(gt[:, ::-1])
    if random.random() < 0.5:
        lq = np.ascontiguousarray(lq[::-1, :])
        gt = np.ascontiguousarray(gt[::-1, :])
    if allow_rot90 and lq.shape[0] == lq.shape[1] and random.random() < 0.5:
        k = random.randint(1, 3)
        lq = np.ascontiguousarray(np.rot90(lq, k))
        gt = np.ascontiguousarray(np.rot90(gt, k))
    return lq, gt


class PairedDehazeDataset(Dataset):
    """Generic paired dehazing dataset supporting dynamic patch sizes and optional native resize."""

    def __init__(self, pairs: List[Tuple[Path, Path]], length: int,
                 crop_hw: Tuple[int, int], resize_wh: Optional[Tuple[int, int]] = None):
        self.pairs = pairs
        self.length = length
        self.crop_hw = crop_hw
        self.resize_wh = resize_wh

    def set_crop_hw(self, crop_hw: Tuple[int, int]):
        self.crop_hw = crop_hw

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        lq_path, gt_path = self.pairs[idx % len(self.pairs)]
        lq = load_rgb_uint8(lq_path, self.resize_wh)
        gt = load_rgb_uint8(gt_path, self.resize_wh)
        if lq.shape != gt.shape:
            with Image.open(lq_path) as il:
                gt = load_rgb_uint8(gt_path, il.size)

        lq, gt = crop_or_pad_pair(lq, gt, self.crop_hw[0], self.crop_hw[1])
        lq, gt = augment_pair(lq, gt, allow_rot90=(self.crop_hw[0] == self.crop_hw[1]))

        lq_t = torch.from_numpy(lq).permute(2, 0, 1).float() / 255.0
        gt_t = torch.from_numpy(gt).permute(2, 0, 1).float() / 255.0
        return lq_t, gt_t


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def lr_at_step(step: int, total_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    progress = min(max(float(step - warmup_steps) / float(denom), 0.0), 1.0)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: torch.nn.Module, val_pairs: List[Tuple[Path, Path]],
             device: torch.device, amp_dtype: Optional[torch.dtype],
             resize_wh: Optional[Tuple[int, int]] = None,
             max_images: int = 0) -> dict:
    model.eval()
    subset = val_pairs[:max_images] if max_images > 0 else val_pairs
    psnr_rgb, ssim_rgb, psnr_y, ssim_y = [], [], [], []
    autocast_ctx = torch.amp.autocast('cuda', dtype=amp_dtype) if amp_dtype is not None else nullcontext()

    for lq_path, gt_path in subset:
        lq_u8 = load_rgb_uint8(lq_path, resize_wh)
        gt_u8 = load_rgb_uint8(gt_path, resize_wh)
        x = (torch.from_numpy(lq_u8).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0)
        with autocast_ctx:
            out = model(x)['output'].clamp(0.0, 1.0)
        pred_u8 = (out[0].float().permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        m = compute_metrics_u8(pred_u8, gt_u8)
        psnr_rgb.append(m['psnr_rgb'])
        ssim_rgb.append(m['ssim_rgb'])
        psnr_y.append(m['psnr_y'])
        ssim_y.append(m['ssim_y'])

    return {
        'count': len(subset),
        'psnr_rgb': float(np.mean(psnr_rgb)),
        'ssim_rgb': float(np.mean(ssim_rgb)),
        'psnr_y': float(np.mean(psnr_y)),
        'ssim_y': float(np.mean(ssim_y)),
    }


def save_checkpoint(path: Path, step: int, model: FSRNet, ema_model: FSRNet,
                    optimizer: torch.optim.Optimizer, best_psnr: float, args_dict: dict):
    payload = {
        'step': step,
        'model': model.state_dict(),
        'ema': ema_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'best_psnr': best_psnr,
        'args': args_dict,
    }
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Unified training script for FSR-Net')
    p.add_argument('--preset', type=str, default='custom', choices=sorted(PRESETS.keys()))
    p.add_argument('--train-hazy', type=Path, required=True)
    p.add_argument('--train-gt', type=Path, required=True)
    p.add_argument('--val-hazy', type=Path, default=None)
    p.add_argument('--val-gt', type=Path, default=None)
    p.add_argument('--pair-mode', type=str, default='auto', choices=['auto', 'exact', 'stem', 'role', 'prefix'])
    p.add_argument('--out-dir', type=Path, required=True)

    p.add_argument('--crop-size', type=str, default=None)
    p.add_argument('--polish-start-step', type=int, default=0)
    p.add_argument('--polish-crop-sizes', type=str, default='')
    p.add_argument('--resize-to', type=str, default='')

    p.add_argument('--total-steps', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--micro-batch', type=int, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--min-lr', type=float, default=None)
    p.add_argument('--warmup-steps', type=int, default=None)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--mixup-prob', type=float, default=None)
    p.add_argument('--amp', type=str, default='bf16', choices=['bf16', 'fp16', 'none'])

    p.add_argument('--l1-weight', type=float, default=1.0)
    p.add_argument('--log-mse-weight', type=float, default=0.01)
    p.add_argument('--ssim-weight', type=float, default=0.10)
    p.add_argument('--fft-weight', type=float, default=0.08)
    p.add_argument('--stage1-weight', type=float, default=0.20)
    p.add_argument('--stage1-fft-weight', type=float, default=0.04)
    p.add_argument('--aux-q-weight', type=float, default=0.10)

    p.add_argument('--init-ckpt', type=Path, default=None, help='Initialize weights for fine-tuning')
    p.add_argument('--resume', type=Path, default=None, help='Resume full training state from checkpoint')
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--val-max-images', type=int, default=0)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    return p


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    defaults = {
        'crop_size': '256x256',
        'polish_start_step': 0,
        'polish_crop_sizes': '',
        'resize_to': '',
        'total_steps': 200000,
        'batch_size': 16,
        'micro_batch': 4,
        'lr': 3e-4,
        'min_lr': 1e-6,
        'warmup_steps': 2000,
        'mixup_prob': 0.20,
    }
    preset = PRESETS[args.preset]
    for k, fallback in defaults.items():
        val = getattr(args, k)
        if val is None or (isinstance(val, (int, str)) and k in ('polish_start_step', 'polish_crop_sizes', 'resize_to') and not val):
            setattr(args, k, preset.get(k, fallback))
    return args


def main():
    args = resolve_args(build_parser().parse_args())
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = None
    if device.type == 'cuda' and args.amp == 'bf16':
        amp_dtype = torch.bfloat16
    elif device.type == 'cuda' and args.amp == 'fp16':
        amp_dtype = torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))

    resize_wh = parse_wh(args.resize_to)
    train_pairs = [(lq, gt) for lq, gt in discover_pairs(args.train_hazy, args.train_gt, args.pair_mode) if gt is not None]
    val_pairs = []
    if args.val_hazy and args.val_gt:
        val_pairs = [(lq, gt) for lq, gt in discover_pairs(args.val_hazy, args.val_gt, args.pair_mode) if gt is not None]

    base_crop = parse_hw(args.crop_size)
    polish_crops = [parse_hw(s) for s in args.polish_crop_sizes.split(',') if s.strip()]
    accum_steps = max(1, math.ceil(args.batch_size / args.micro_batch))

    dataset = PairedDehazeDataset(train_pairs, length=max(len(train_pairs) * 4, 2048),
                                  crop_hw=base_crop, resize_wh=resize_wh)
    loader = DataLoader(dataset, batch_size=args.micro_batch, shuffle=True,
                        num_workers=args.num_workers, pin_memory=(device.type == 'cuda'), drop_last=True)

    model = FSRNet().to(device)
    ema_model = FSRNet().to(device)
    if args.init_ckpt is not None:
        sd = extract_state_dict(torch.load(args.init_ckpt, map_location='cpu', weights_only=False))
        model.load_state_dict(sd, strict=True)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    criterion = FSRCompositeLoss(
        l1_weight=args.l1_weight,
        log_mse_weight=args.log_mse_weight,
        ssim_weight=args.ssim_weight,
        fft_weight=args.fft_weight,
        stage1_weight=args.stage1_weight,
        stage1_fft_weight=args.stage1_fft_weight,
        aux_q_weight=args.aux_q_weight,
    ).to(device)

    start_step = 0
    best_psnr = -1.0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'], strict=True)
        ema_model.load_state_dict(ckpt.get('ema', ckpt['model']), strict=True)
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        start_step = int(ckpt.get('step', 0))
        best_psnr = float(ckpt.get('best_psnr', -1.0))

    writer = SummaryWriter(log_dir=str(args.out_dir / 'tb'))
    args_json = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out_dir / 'config.json').write_text(json.dumps(args_json, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f'Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)} | Params: {sum(p.numel() for p in model.parameters()):,}')
    print(f'Device: {device} | AMP: {args.amp} | Batch: {args.micro_batch}x{accum_steps} | Start step: {start_step}/{args.total_steps}')

    data_iter = iter(loader)
    t_last = time.time()
    loss_acc = 0.0

    for step in range(start_step + 1, args.total_steps + 1):
        if polish_crops and args.polish_start_step > 0 and step >= args.polish_start_step:
            chosen = random.choice(polish_crops)
            if chosen != dataset.crop_hw:
                dataset.set_crop_hw(chosen)
                data_iter = iter(loader)

        cur_lr = lr_at_step(step - 1, args.total_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg['lr'] = cur_lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(accum_steps):
            try:
                lq, gt = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                lq, gt = next(data_iter)

            lq = lq.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)

            if args.mixup_prob > 0 and lq.shape[0] > 1 and random.random() < args.mixup_prob:
                lam = float(np.random.beta(1.2, 1.2))
                perm = torch.randperm(lq.shape[0], device=device)
                lq = lam * lq + (1.0 - lam) * lq[perm]
                gt = lam * gt + (1.0 - lam) * gt[perm]

            ctx = torch.amp.autocast('cuda', dtype=amp_dtype) if amp_dtype is not None else nullcontext()
            with ctx:
                out_dict = model(lq)
                loss, _ = criterion(out_dict, gt)
                loss_scaled = loss / accum_steps

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            step_loss += float(loss.detach()) / accum_steps

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        update_ema(ema_model, model, args.ema_decay)
        loss_acc += step_loss

        if step % args.log_every == 0:
            dt = max(time.time() - t_last, 1e-6)
            speed = args.log_every / dt
            avg_loss = loss_acc / args.log_every
            loss_acc = 0.0
            t_last = time.time()
            writer.add_scalar('train/loss', avg_loss, step)
            writer.add_scalar('train/lr', cur_lr, step)
            print(f'[Step {step}/{args.total_steps}] loss={avg_loss:.4f} lr={cur_lr:.2e} speed={speed:.2f} step/s', flush=True)

        if val_pairs and step % args.eval_every == 0:
            metrics = evaluate(ema_model, val_pairs, device, amp_dtype, resize_wh, args.val_max_images)
            writer.add_scalar('val/psnr_rgb', metrics['psnr_rgb'], step)
            writer.add_scalar('val/ssim_rgb', metrics['ssim_rgb'], step)
            writer.add_scalar('val/psnr_y', metrics['psnr_y'], step)
            writer.add_scalar('val/ssim_y', metrics['ssim_y'], step)
            print(
                f'[Eval {step}] N={metrics["count"]} RGB={metrics["psnr_rgb"]:.4f}/{metrics["ssim_rgb"]:.4f} '
                f'Y={metrics["psnr_y"]:.4f}/{metrics["ssim_y"]:.4f}',
                flush=True,
            )
            if metrics['psnr_rgb'] > best_psnr:
                best_psnr = metrics['psnr_rgb']
                save_checkpoint(args.out_dir / 'checkpoints' / 'best_ema.pth', step, model, ema_model, optimizer, best_psnr, args_json)
                print(f'  -> New best EMA saved (PSNR_RGB={best_psnr:.4f})', flush=True)

        if step % args.save_every == 0 or step == args.total_steps:
            save_checkpoint(args.out_dir / 'checkpoints' / 'latest.pth', step, model, ema_model, optimizer, best_psnr, args_json)

    writer.close()


if __name__ == '__main__':
    main()
