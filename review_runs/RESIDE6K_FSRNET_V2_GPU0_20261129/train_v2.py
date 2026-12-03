"""End-to-end training script for FSRNetV2 on RESIDE-6K (GPU0)."""
import argparse
import copy
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pyiqa

ROOT = Path('/home/hexiaodong/code/FSR-Net_revision_20261027')
RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from basicsr.archs import build_network
from basicsr.models.cal_ssim import SSIM

SPLIT_MANIFEST = ROOT / 'review_runs/RESIDE6K_FORMAL_STAGE2_GPU0_20261121/split_manifest.json'
HARD_SAMPLING = ROOT / 'review_runs/RESIDE6K_PAIRED_ZOOM24K_GPU0_20261128/TRAIN/sampling.json'


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def append_jsonl(path: Path, obj):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj) + '\n')


def fft_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast('cuda', enabled=False):
        pf = torch.fft.rfft2(pred.float())
        tf = torch.fft.rfft2(target.float())
        return F.l1_loss(torch.view_as_real(pf), torch.view_as_real(tf))


class ResideTrainDataset(Dataset):
    def __init__(self, root: Path, pairs: list, crop_size: int = 256):
        self.hazy_dir = root / 'train/hazy'
        self.gt_dir = root / 'train/GT'
        self.names = [r['name'] for r in pairs]
        self.crop_size = crop_size

    def __len__(self):
        return len(self.names)

    def _load_tensor(self, path: Path) -> torch.Tensor:
        arr = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
        return torch.from_numpy(arr.transpose(2, 0, 1))

    def __getitem__(self, idx: int):
        name = self.names[idx]
        lq = self._load_tensor(self.hazy_dir / name)
        gt = self._load_tensor(self.gt_dir / name)

        # 1. Multi-scale random resize (p=0.5, scale in [0.75, 1.65] covering indoor 620/400=1.55)
        if random.random() < 0.5:
            scale = random.uniform(0.75, 1.65)
            _, h, w = lq.shape
            nh = max(self.crop_size, int(round(h * scale)))
            nw = max(self.crop_size, int(round(w * scale)))
            pair = torch.stack((lq, gt), dim=0)
            pair = F.interpolate(pair, size=(nh, nw), mode='bilinear', align_corners=False)
            lq, gt = pair[0], pair[1]

        # 2. Random aligned crop
        _, h, w = lq.shape
        cs = self.crop_size
        top = random.randint(0, h - cs)
        left = random.randint(0, w - cs)
        lq = lq[:, top:top + cs, left:left + cs]
        gt = gt[:, top:top + cs, left:left + cs]

        # 3. Paired horizontal flip only (preserve sky/ceiling vertical orientation)
        if random.random() < 0.5:
            lq = torch.flip(lq, dims=(-1,))
            gt = torch.flip(gt, dims=(-1,))

        # 4. Haze-strength perturbation (50% orig, 25% weaker, 25% stronger)
        r = random.random()
        if r < 0.25:
            s = random.uniform(0.65, 0.90)
            lq = (gt + s * (lq - gt)).clamp(0.0, 1.0)
        elif r < 0.50:
            s = random.uniform(1.10, 1.35)
            lq = (gt + s * (lq - gt)).clamp(0.0, 1.0)

        return lq, gt


def worker_init_fn(_worker_id: int):
    torch.set_num_threads(1)


def gpu_rgb_psnr_u8(pred_clamped: torch.Tensor, gt_t: torch.Tensor) -> float:
    mse = (pred_clamped.mul(255.0).round().double() - gt_t.mul(255.0).round().double()).square().mean()
    if mse == 0:
        return 100.0
    return float(10.0 * torch.log10((255.0 ** 2) / mse))


class ResideDevDataset(Dataset):
    def __init__(self, root: Path, pairs: list):
        self.hazy_dir = root / 'train/hazy'
        self.gt_dir = root / 'train/GT'
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        row = self.pairs[idx]
        lq_np = np.asarray(Image.open(self.hazy_dir / row['name']).convert('RGB'), dtype=np.uint8)
        gt_np = np.asarray(Image.open(self.gt_dir / row['name']).convert('RGB'), dtype=np.uint8)
        lq = torch.from_numpy(lq_np.transpose(2, 0, 1).copy()).float() / 255.0
        gt = torch.from_numpy(gt_np.transpose(2, 0, 1).copy()).float() / 255.0
        return lq, gt, row['gt_sha'], row['name']


def make_ema_model(model: nn.Module) -> nn.Module:
    ema = copy.deepcopy(model)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, step: int, base_decay: float = 0.999):
    decay = min(base_decay, (1.0 + step) / (10.0 + step))
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for eb, b in zip(ema_model.buffers(), model.buffers()):
        eb.copy_(b)


def lr_lambda(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float):
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return (min_lr + (base_lr - min_lr) * cos) / base_lr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--total-steps', type=int, default=300000)
    parser.add_argument('--warmup-steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--micro-batch', type=int, default=16)
    parser.add_argument('--crop-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=4e-4)
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--val-freq', type=int, default=5000)
    parser.add_argument('--save-freq', type=int, default=2500)
    parser.add_argument('--no-bf16', action='store_true')
    parser.add_argument('--resume', type=Path, default=None)
    parser.add_argument('--seed', type=int, default=666)
    args = parser.parse_args()

    assert args.batch_size % args.micro_batch == 0
    accum_steps = args.batch_size // args.micro_batch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True

    device = torch.device('cuda:0')
    use_bf16 = not args.no_bf16

    manifest = json.loads(SPLIT_MANIFEST.read_text())
    root = Path(manifest['dataset_root'])
    train_pairs = manifest['train']
    dev_pairs = manifest['dev']
    assert len(train_pairs) == 5401 and len(dev_pairs) == 599
    hard_dev = set(json.loads(HARD_SAMPLING.read_text())['hard_dev'])
    scale620_indices = list(range(0, len(dev_pairs), 6))[:100]

    train_ds = ResideTrainDataset(root, train_pairs, crop_size=args.crop_size)
    dev_ds = ResideDevDataset(root, dev_pairs)
    train_loader = DataLoader(
        train_ds, batch_size=args.micro_batch, shuffle=True,
        num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True,
        worker_init_fn=worker_init_fn,
    )

    arch_cfg = {'type': 'FSRNetV2'}
    model = build_network(arch_cfg).to(device)
    ema_model = make_ema_model(model)
    params_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda st: lr_lambda(st, args.warmup_steps, args.total_steps, args.lr, args.min_lr),
    )

    ssim_loss_fn = SSIM().to(device)
    rgb_ssim_m = pyiqa.create_metric('ssim', device='cuda', test_y_channel=False, crop_border=0)
    y_psnr_m = pyiqa.create_metric('psnr', device='cuda', test_y_channel=True, crop_border=4)
    y_ssim_m = pyiqa.create_metric('ssim', device='cuda', test_y_channel=True, crop_border=4)

    protocol = {
        'arch': arch_cfg,
        'params': params_count,
        'train_count': len(train_pairs),
        'dev_count': len(dev_pairs),
        'total_steps': args.total_steps,
        'warmup_steps': args.warmup_steps,
        'batch_size': args.batch_size,
        'micro_batch': args.micro_batch,
        'crop_size': args.crop_size,
        'lr': args.lr,
        'min_lr': args.min_lr,
        'bf16': use_bf16,
        'ema_decay': 0.999,
        'augmentation': 'multi-scale [0.75, 1.65] p=0.5 + 256 crop + hflip p=0.5 + haze strength [0.65-0.90, 1.10-1.35]',
        'loss': 'L1(out,gt) + 0.1*(1-SSIM) + 0.1*FFT_L1 + 0.2*(L1(stage1,gt)+0.1*FFT_L1) + 0.1*L1(aux_q, avgpool4(gt))',
    }
    atomic_json(RUN_DIR / 'protocol.json', protocol)

    step = 0
    best_rgb = -1.0
    best_y = -1.0
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        ema_model.load_state_dict(ck['ema'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        step = int(ck['step'])
        best_rgb = float(ck.get('best_rgb', -1.0))
        best_y = float(ck.get('best_y', -1.0))
        print(f"Resumed from {args.resume} at step {step}", flush=True)

    stopped = False

    def handle_stop(_sig, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    def save_ckpt(path: Path):
        tmp = path.with_suffix('.pth.tmp')
        torch.save({
            'step': step,
            'model': model.state_dict(),
            'ema': ema_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_rgb': best_rgb,
            'best_y': best_y,
            'arch_cfg': arch_cfg,
        }, tmp)
        tmp.replace(path)

    @torch.inference_mode()
    def validate(cur_step: int):
        nonlocal best_rgb, best_y
        t_val = time.time()
        ema_model.eval()
        rgb_psnrs, rgb_ssims, y_psnrs, y_ssims, s1_psnrs = [], [], [], [], []
        hard_psnrs, other_psnrs = [], []

        for idx in range(len(dev_ds)):
            lq, gt, gt_sha, _ = dev_ds[idx]
            lq = lq.unsqueeze(0).to(device)
            gt = gt.unsqueeze(0).to(device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                res = ema_model(lq)
            pred = res['output'].float().clamp(0.0, 1.0)
            s1 = res['stage1'].float().clamp(0.0, 1.0)

            pred_u8_t = pred.mul(255.0).round() / 255.0
            rp = gpu_rgb_psnr_u8(pred, gt)
            rs = float(rgb_ssim_m(pred_u8_t, gt))
            sp = gpu_rgb_psnr_u8(s1, gt)
            yp = float(y_psnr_m(pred, gt))
            ys = float(y_ssim_m(pred, gt))

            rgb_psnrs.append(rp)
            rgb_ssims.append(rs)
            y_psnrs.append(yp)
            y_ssims.append(ys)
            s1_psnrs.append(sp)
            if gt_sha in hard_dev:
                hard_psnrs.append(rp)
            else:
                other_psnrs.append(rp)

        # Indoor-scale (620x460) monitor on fixed 100 dev images
        s620_rgb, s620_y = [], []
        for idx in scale620_indices:
            lq, gt, _, _ = dev_ds[idx]
            lq_up = F.interpolate(lq.unsqueeze(0).to(device), size=(460, 620), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            gt_up = F.interpolate(gt.unsqueeze(0).to(device), size=(460, 620), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                pred_up = ema_model(lq_up)['output'].float().clamp(0.0, 1.0)
            s620_rgb.append(gpu_rgb_psnr_u8(pred_up, gt_up))
            s620_y.append(float(y_psnr_m(pred_up, gt_up)))

        summary = {
            'step': cur_step,
            'rgb_psnr': float(np.mean(rgb_psnrs)),
            'rgb_ssim': float(np.mean(rgb_ssims)),
            'y_psnr': float(np.mean(y_psnrs)),
            'y_ssim': float(np.mean(y_ssims)),
            'stage1_rgb_psnr': float(np.mean(s1_psnrs)),
            'hard_rgb_psnr': float(np.mean(hard_psnrs)),
            'other_rgb_psnr': float(np.mean(other_psnrs)),
            'scale620_rgb_psnr': float(np.mean(s620_rgb)),
            'scale620_y_psnr': float(np.mean(s620_y)),
            'val_sec': time.time() - t_val,
        }
        if summary['rgb_psnr'] > best_rgb:
            best_rgb = summary['rgb_psnr']
            save_ckpt(RUN_DIR / 'best_ema_rgb.pth')
            atomic_json(RUN_DIR / 'best_ema_rgb.json', summary)
        if summary['y_psnr'] > best_y:
            best_y = summary['y_psnr']
            save_ckpt(RUN_DIR / 'best_ema_y.pth')
            atomic_json(RUN_DIR / 'best_ema_y.json', summary)

        summary['best_rgb'] = best_rgb
        summary['best_y'] = best_y
        append_jsonl(RUN_DIR / 'metrics.jsonl', summary)
        print('VAL ' + json.dumps(summary), flush=True)
        return summary

    data_iter = iter(train_loader)
    t_start = time.time()
    t_log = t_start
    loss_acc = 0.0
    l_final_acc = 0.0
    l_s1_acc = 0.0
    log_steps = 0

    model.train()
    while step < args.total_steps and not stopped:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_final = 0.0
        step_s1 = 0.0

        for _ in range(accum_steps):
            try:
                lq, gt = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                lq, gt = next(data_iter)
            lq = lq.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                res = model(lq)
            out = res['output'].float()
            s1 = res['stage1'].float()
            aux_q = res['aux_q'].float()

            l_final = F.l1_loss(out, gt) + 0.1 * (1.0 - ssim_loss_fn(out.clamp(0.0, 1.0), gt)) + 0.1 * fft_l1_loss(out, gt)
            l_stage1 = 0.2 * (F.l1_loss(s1, gt) + 0.1 * fft_l1_loss(s1, gt))
            l_aux = 0.1 * F.l1_loss(aux_q, F.avg_pool2d(gt, kernel_size=4, stride=4))
            loss = (l_final + l_stage1 + l_aux) / accum_steps
            loss.backward()

            step_loss += float(loss.detach())
            step_final += float(l_final.detach()) / accum_steps
            step_s1 += float(l_stage1.detach()) / accum_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        step += 1
        update_ema(ema_model, model, step, base_decay=0.999)

        loss_acc += step_loss
        l_final_acc += step_final
        l_s1_acc += step_s1
        log_steps += 1

        if step % 50 == 0:
            now = time.time()
            dt = now - t_log
            sps = log_steps / max(dt, 1e-6)
            eta_h = (args.total_steps - step) / max(sps, 1e-6) / 3600.0
            cur_lr = optimizer.param_groups[0]['lr']
            msg = {
                'step': step,
                'loss': round(loss_acc / log_steps, 5),
                'l_final': round(l_final_acc / log_steps, 5),
                'l_s1': round(l_s1_acc / log_steps, 5),
                'lr': cur_lr,
                'steps_per_sec': round(sps, 3),
                'eta_hours': round(eta_h, 2),
                'elapsed_sec': round(now - t_start, 1),
            }
            print('TRAIN ' + json.dumps(msg), flush=True)
            atomic_json(RUN_DIR / 'status.json', {'phase': 'training', **msg, 'best_rgb': best_rgb, 'best_y': best_y})
            t_log = now
            loss_acc = 0.0
            l_final_acc = 0.0
            l_s1_acc = 0.0
            log_steps = 0

        if step == 1000 or step % args.val_freq == 0:
            validate(step)
            model.train()

        if step % args.save_freq == 0:
            save_ckpt(RUN_DIR / 'latest.pth')

    save_ckpt(RUN_DIR / 'latest.pth')
    atomic_json(RUN_DIR / 'status.json', {
        'phase': 'stopped' if stopped else 'complete',
        'step': step,
        'best_rgb': best_rgb,
        'best_y': best_y,
    })
    print(f"FINISHED phase={'stopped' if stopped else 'complete'} step={step}", flush=True)


if __name__ == '__main__':
    main()
