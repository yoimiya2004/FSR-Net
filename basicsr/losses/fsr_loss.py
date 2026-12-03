"""Shared composite frequency-spatial supervision loss for FSR-Net."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window_2d(window_size: int, sigma: float, channels: int,
                        device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = torch.outer(g, g).view(1, 1, window_size, window_size)
    return w2d.expand(channels, 1, window_size, window_size).contiguous().to(dtype)


def ssim_torch(pred: torch.Tensor, target: torch.Tensor,
               window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Differentiable mean SSIM computed in FP32 for numerical stability."""
    c = pred.shape[1]
    pad = window_size // 2
    x = pred.float()
    y = target.float()
    win = _gaussian_window_2d(window_size, sigma, c, x.device, x.dtype)

    mu_x = F.conv2d(x, win, padding=pad, groups=c)
    mu_y = F.conv2d(y, win, padding=pad, groups=c)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = F.conv2d(x * x, win, padding=pad, groups=c) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=pad, groups=c) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=pad, groups=c) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return (num / den.clamp_min(1e-12)).mean()


def psnr_loss_torch(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Log-MSE / negative-PSNR surrogate loss normalized so scale is comparable across image sizes."""
    mse = ((pred.float() - target.float()) ** 2).mean(dim=(1, 2, 3))
    return (10.0 / math.log(10.0)) * torch.log(mse + eps).mean()


def fft_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Ortho-normalized 2D rFFT real+imag L1 discrepancy in FP32."""
    pf = torch.fft.rfft2(pred.float(), norm='ortho')
    tf = torch.fft.rfft2(target.float(), norm='ortho')
    return F.l1_loss(pf.real, tf.real) + F.l1_loss(pf.imag, tf.imag)


class FSRCompositeLoss(nn.Module):
    """Unified multi-domain loss for two-stage FSR-Net training."""

    def __init__(self,
                 l1_weight: float = 1.0,
                 log_mse_weight: float = 0.01,
                 ssim_weight: float = 0.10,
                 fft_weight: float = 0.08,
                 stage1_weight: float = 0.20,
                 stage1_fft_weight: float = 0.04,
                 aux_q_weight: float = 0.10):
        super().__init__()
        self.l1_weight = l1_weight
        self.log_mse_weight = log_mse_weight
        self.ssim_weight = ssim_weight
        self.fft_weight = fft_weight
        self.stage1_weight = stage1_weight
        self.stage1_fft_weight = stage1_fft_weight
        self.aux_q_weight = aux_q_weight

    def forward(self, out_dict: dict, gt: torch.Tensor):
        pred = out_dict['output']
        s1 = out_dict.get('stage1', None)
        aux_q = out_dict.get('aux_q', None)

        losses = {}
        total = pred.new_zeros((), dtype=torch.float32)

        if self.l1_weight > 0:
            l1 = F.l1_loss(pred.float(), gt.float())
            losses['l1'] = l1.detach()
            total = total + self.l1_weight * l1

        if self.log_mse_weight > 0:
            lm = psnr_loss_torch(pred, gt)
            losses['log_mse'] = lm.detach()
            total = total + self.log_mse_weight * lm

        if self.ssim_weight > 0:
            ssim_l = 1.0 - ssim_torch(pred, gt)
            losses['ssim'] = ssim_l.detach()
            total = total + self.ssim_weight * ssim_l

        if self.fft_weight > 0:
            fl = fft_l1_loss(pred, gt)
            losses['fft'] = fl.detach()
            total = total + self.fft_weight * fl

        if s1 is not None and self.stage1_weight > 0:
            s1_l1 = F.l1_loss(s1.float(), gt.float())
            losses['s1_l1'] = s1_l1.detach()
            total = total + self.stage1_weight * s1_l1
            if self.stage1_fft_weight > 0:
                s1_fft = fft_l1_loss(s1, gt)
                losses['s1_fft'] = s1_fft.detach()
                total = total + self.stage1_fft_weight * s1_fft

        if aux_q is not None and self.aux_q_weight > 0:
            gt_q = F.avg_pool2d(gt.float(), kernel_size=4, stride=4)
            if aux_q.shape[-2:] != gt_q.shape[-2:]:
                aux_q_cmp = aux_q[..., :gt_q.shape[-2], :gt_q.shape[-1]]
            else:
                aux_q_cmp = aux_q
            aq = F.l1_loss(aux_q_cmp.float(), gt_q)
            losses['aux_q'] = aq.detach()
            total = total + self.aux_q_weight * aq

        losses['total'] = total.detach()
        return total, losses
