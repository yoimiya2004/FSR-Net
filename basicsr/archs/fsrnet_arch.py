"""FSR-Net: Coarse-to-Fine Image Dehazing Network with Frequency-Spatial Refinement."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

try:
    from basicsr.utils.registry import ARCH_REGISTRY
except Exception:
    ARCH_REGISTRY = None

selective_scan_fn = None
if torch.cuda.is_available():
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except Exception:
        selective_scan_fn = None


def haar_dwt(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 2D Haar DWT: (B, C, H, W) -> (B, 4*C, H/2, W/2) ordered [LL, HL, LH, HH]."""
    x00 = x[:, :, 0::2, 0::2]
    x10 = x[:, :, 1::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = (x00 + x10 + x01 + x11) * 0.5
    hl = (-x00 - x10 + x01 + x11) * 0.5
    lh = (-x00 + x10 - x01 + x11) * 0.5
    hh = (x00 - x10 - x01 + x11) * 0.5
    return torch.cat((ll, hl, lh, hh), dim=1)


def haar_iwt(x: torch.Tensor) -> torch.Tensor:
    """Inverse orthonormal 2D Haar DWT: (B, 4*C, H/2, W/2) -> (B, C, H, W)."""
    b, c4, h, w = x.shape
    c = c4 // 4
    ll, hl, lh, hh = x[:, :c], x[:, c:2 * c], x[:, 2 * c:3 * c], x[:, 3 * c:]
    x00 = (ll - hl - lh + hh) * 0.5
    x10 = (ll - hl + lh - hh) * 0.5
    x01 = (ll + hl - lh - hh) * 0.5
    x11 = (ll + hl + lh + hh) * 0.5
    packed = torch.stack((x00, x01, x10, x11), dim=2).reshape(b, c4, h, w)
    return F.pixel_shuffle(packed, 2)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class RepConv3x3(nn.Module):
    """Structural re-parameterized 3x3 + 1x1 + identity conv; zero extra inference cost after deploy."""

    def __init__(self, in_c: int, out_c: int, deploy: bool = False):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.deploy = deploy
        if deploy:
            self.reparam = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=True)
        else:
            self.conv3 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=True)
            self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=1, padding=0, bias=True)
            self.has_id = (in_c == out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.reparam(x)
        out = self.conv3(x) + self.conv1(x)
        if self.has_id:
            out = out + x
        return out

    def get_equivalent_kernel_bias(self):
        w3 = self.conv3.weight.detach().clone()
        b3 = self.conv3.bias.detach().clone()
        w1 = F.pad(self.conv1.weight.detach().clone(), (1, 1, 1, 1))
        b1 = self.conv1.bias.detach().clone()
        w = w3 + w1
        b = b3 + b1
        if self.has_id:
            wid = torch.zeros_like(w)
            idx = torch.arange(self.in_c, device=w.device)
            wid[idx, idx, 1, 1] = 1.0
            w = w + wid
        return w, b

    def switch_to_deploy(self):
        if self.deploy:
            return
        w, b = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv2d(self.in_c, self.out_c, kernel_size=3, padding=1, bias=True).to(w.device, w.dtype)
        self.reparam.weight.data.copy_(w)
        self.reparam.bias.data.copy_(b)
        del self.conv3, self.conv1
        self.deploy = True


class SKFusion(nn.Module):
    """Selective Kernel skip-connection fusion."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid, channels * 2, kernel_size=1, bias=True),
        )

    def forward(self, dec_feat: torch.Tensor, enc_feat: torch.Tensor) -> torch.Tensor:
        s = (dec_feat + enc_feat).mean(dim=(2, 3), keepdim=True)
        w = self.mlp(s).reshape(dec_feat.shape[0], 2, dec_feat.shape[1], 1, 1)
        w = F.softmax(w, dim=1)
        return w[:, 0] * dec_feat + w[:, 1] * enc_feat


class WaveletDown(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_c * 4, out_c, kernel_size=1, bias=True),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(haar_dwt(x))


class PixelShuffleUp(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.proj = nn.Conv2d(in_c, out_c * 4, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(self.proj(x), 2)


class MultiScaleNAFBlock(nn.Module):
    """LayerNorm2d NAFBlock with parallel 3x3 + 5x5 depthwise branches for multi-scale detail."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2,
                 use_rep: bool = False, multiscale_dw: bool = True):
        super().__init__()
        dw_c = c * dw_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_c, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_c, dw_c, kernel_size=3, padding=1, groups=dw_c, bias=True)
        self.conv2_wide = (
            nn.Conv2d(dw_c, dw_c, kernel_size=5, padding=2, groups=dw_c, bias=True)
            if multiscale_dw else None
        )
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_c // 2, dw_c // 2, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_c // 2, c, kernel_size=1, bias=True)
        self.rep = RepConv3x3(c, c) if use_rep else None

        ffn_c = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_c, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_c // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(self.norm1(x))
        if self.conv2_wide is not None:
            y = self.conv2(y) + self.conv2_wide(y)
        else:
            y = self.conv2(y)
        y = self.sg(y)
        y = y * self.sca(y)
        y = self.conv3(y)
        if self.rep is not None:
            y = self.rep(y)
        x = x + y * self.beta

        y = self.conv4(self.norm2(x))
        y = self.sg(y)
        y = self.conv5(y)
        return x + y * self.gamma


class AxialSS2D(nn.Module):
    """Resolution-invariant decoupled row/col bidirectional selective scan (native scale=1.0)."""

    def __init__(self, d_model: int, d_state: int = 16, expand: float = 2.0, axis: str = 'horizontal'):
        super().__init__()
        if axis not in ('horizontal', 'vertical'):
            raise ValueError(f'Unsupported axis: {axis}')
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(round(d_model * expand))
        self.dt_rank = max(math.ceil(d_model / 16), 1)
        self.axis = axis

        self.in_proj = nn.Conv2d(d_model, self.d_inner * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=3, padding=1,
                                groups=self.d_inner, bias=True)

        self.x_proj_weight = nn.Parameter(
            torch.empty(2, self.dt_rank + 2 * d_state, self.d_inner))
        nn.init.kaiming_uniform_(self.x_proj_weight, a=math.sqrt(5))

        dt_init_std = self.dt_rank ** -0.5
        dt_w = torch.empty(2, self.d_inner, self.dt_rank).uniform_(-dt_init_std, dt_init_std)
        self.dt_projs_weight = nn.Parameter(dt_w)

        dt = torch.exp(
            torch.rand(2, self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_projs_bias = nn.Parameter(inv_dt)

        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), 'n -> d n', d=self.d_inner)
        self.A_logs = nn.Parameter(repeat(torch.log(A), 'd n -> (r d) n', r=2).contiguous())
        self.Ds = nn.Parameter(torch.ones(2 * self.d_inner))

        self.out_norm = LayerNorm2d(self.d_inner)
        self.out_proj = nn.Conv2d(self.d_inner, d_model, kernel_size=1, bias=False)

    def _scan_ref(self, u, dt, A, B, C, D):
        b, kd, l = u.shape
        k, d, n = 2, self.d_inner, self.d_state
        u_ = u.view(b, k, d, l)
        dt_ = dt.view(b, k, d, l)
        A_ = A.view(k, d, n)
        D_ = D.view(k, d)
        state = u.new_zeros(b, k, d, n)
        ys = []
        for i in range(l):
            di = dt_[..., i, None]
            state = torch.exp(di * A_[None]) * state + di * B[:, :, None, :, i] * u_[..., i, None]
            ys.append((state * C[:, :, None, :, i]).sum(-1) + D_[None] * u_[..., i])
        return torch.stack(ys, dim=-1).view(b, kd, l)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        dtype = x.dtype
        v, z = self.in_proj(x).chunk(2, dim=1)
        v = F.silu(self.dwconv(v))

        if self.axis == 'horizontal':
            seq = v.permute(0, 2, 1, 3).contiguous().reshape(b * h, self.d_inner, w)
            b_eff, seq_len = b * h, w
        else:
            seq = v.permute(0, 3, 1, 2).contiguous().reshape(b * w, self.d_inner, h)
            b_eff, seq_len = b * w, h

        xs = torch.stack((seq, torch.flip(seq, dims=(-1,))), dim=1)
        x_dbl = torch.einsum('b k d l, k c d -> b k c l', xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum('b k r l, k d r -> b k d l', dts, self.dt_projs_weight)

        with torch.amp.autocast('cuda', enabled=False):
            u_f = xs.float().reshape(b_eff, 2 * self.d_inner, seq_len)
            dt_f = F.softplus(dts.float().reshape(b_eff, 2 * self.d_inner, seq_len) + self.dt_projs_bias.float().view(1, -1, 1))
            As = -torch.exp(self.A_logs.float()).view(2 * self.d_inner, self.d_state)
            Bs_f = Bs.float().contiguous()
            Cs_f = Cs.float().contiguous()
            Ds_f = self.Ds.float().view(-1)

            if selective_scan_fn is not None and u_f.is_cuda:
                out_y = selective_scan_fn(
                    u_f, dt_f, As, Bs_f, Cs_f, Ds_f,
                    z=None, delta_bias=None, delta_softplus=False, return_last_state=False
                )
            else:
                out_y = self._scan_ref(u_f, dt_f, As, Bs_f, Cs_f, Ds_f)

            out_y = out_y.view(b_eff, 2, self.d_inner, seq_len)
            y_seq = out_y[:, 0] + torch.flip(out_y[:, 1], dims=(-1,))

        if self.axis == 'horizontal':
            y = y_seq.view(b, h, self.d_inner, w).permute(0, 2, 1, 3).contiguous()
        else:
            y = y_seq.view(b, w, self.d_inner, h).permute(0, 2, 3, 1).contiguous()

        y = y.to(dtype)
        y = self.out_norm(y) * F.silu(z)
        return self.out_proj(y)


class SpectralFFTBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        _, c, h, w = x.shape
        with torch.amp.autocast('cuda', enabled=False):
            xf = torch.fft.rfft2(x.float(), norm='ortho')
            feat = torch.cat((xf.real, xf.imag), dim=1)
            delta = self.net(feat)
            dr, di = delta.split(c, dim=1)
            xf_out = torch.complex(xf.real + dr, xf.imag + di)
            out = torch.fft.irfft2(xf_out, s=(h, w), norm='ortho')
        return out.to(dtype)


class LocalChannelFFN(nn.Module):
    def __init__(self, dim: int, expand: float = 2.0, channel_groups: int = 4):
        super().__init__()
        hidden = max(int(dim * expand / 2), 1)
        self.groups = math.gcd(hidden, channel_groups)
        self.proj_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.local_dw = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.chan_mix = nn.Conv2d(hidden, hidden, kernel_size=1, groups=self.groups, bias=False)
        self.act = nn.GELU()
        self.inter_scale = nn.Parameter(torch.zeros(1, hidden, 1, 1))
        self.proj_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)

    def _shuffle(self, x: torch.Tensor) -> torch.Tensor:
        if self.groups == 1:
            return x
        b, c, h, w = x.shape
        return x.view(b, self.groups, c // self.groups, h, w).transpose(1, 2).contiguous().view(b, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        l_seed, c_seed = self.proj_in(x).chunk(2, dim=1)
        lf = self.act(self.local_dw(l_seed))
        cf = self._shuffle(self.act(self.chan_mix(c_seed)))
        return self.proj_out(lf + cf + self.inter_scale * (lf * cf))


class DualDomainSSMBlock(nn.Module):
    """LayerNorm2d dual-domain SSM + optional 2D FFT block."""

    def __init__(self, dim: int, axis: str, d_state: int = 16,
                 expand: float = 2.0, use_fft: bool = False):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.ssm = AxialSS2D(dim, d_state=d_state, expand=expand, axis=axis)
        self.fft = SpectralFFTBlock(dim) if use_fft else None
        self.skip1 = nn.Parameter(torch.ones(1, dim, 1, 1))

        self.norm2 = LayerNorm2d(dim)
        self.ffn = LocalChannelFFN(dim, expand=expand)
        self.skip2 = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x)
        y = self.ssm(z)
        if self.fft is not None:
            y = y + self.fft(z)
        x = x * self.skip1 + y
        return x * self.skip2 + self.ffn(self.norm2(x))


class Stage1WaveletSSM(nn.Module):
    """Coarse wavelet U-Net (1/2 -> 1/16) with LayerNorm2d and multi-scale frequency priors."""

    def __init__(self, in_chn: int = 3, dims=(32, 64, 104, 144),
                 enc_blocks=(2, 2, 3), mid_blocks: int = 4, dec_blocks=(3, 2, 2),
                 d_state: int = 16, expand: float = 2.0):
        super().__init__()
        c0, c1, c2, c3 = dims
        self.dims = dims
        self.stem = nn.Conv2d(in_chn, c0, kernel_size=3, padding=1, bias=True)

        self.enc0 = nn.Sequential(*[MultiScaleNAFBlock(c0, multiscale_dw=False) for _ in range(enc_blocks[0])])
        self.down1 = WaveletDown(c0, c1)

        self.enc1 = nn.Sequential(*[
            DualDomainSSMBlock(c1, axis=('horizontal' if i % 2 == 0 else 'vertical'),
                               d_state=d_state, expand=expand, use_fft=False)
            for i in range(enc_blocks[1])
        ])
        self.down2 = WaveletDown(c1, c2)

        self.enc2 = nn.Sequential(*[
            DualDomainSSMBlock(c2, axis=('horizontal' if i % 2 == 0 else 'vertical'),
                               d_state=d_state, expand=expand, use_fft=False)
            for i in range(enc_blocks[2])
        ])
        self.down3 = WaveletDown(c2, c3)

        self.bottleneck = nn.Sequential(*[
            DualDomainSSMBlock(c3, axis=('horizontal' if i % 2 == 0 else 'vertical'),
                               d_state=d_state, expand=expand, use_fft=True)
            for i in range(mid_blocks)
        ])

        self.up3 = PixelShuffleUp(c3, c2)
        self.fuse2 = SKFusion(c2)
        self.dec2 = nn.Sequential(*[
            DualDomainSSMBlock(c2, axis=('horizontal' if i % 2 == 0 else 'vertical'),
                               d_state=d_state, expand=expand, use_fft=False)
            for i in range(dec_blocks[0])
        ])

        self.up2 = PixelShuffleUp(c2, c1)
        self.fuse1 = SKFusion(c1)
        self.dec1 = nn.Sequential(*[
            DualDomainSSMBlock(c1, axis=('horizontal' if i % 2 == 0 else 'vertical'),
                               d_state=d_state, expand=expand, use_fft=False)
            for i in range(dec_blocks[1])
        ])

        self.up1 = PixelShuffleUp(c1, c0)
        self.fuse0 = SKFusion(c0)
        self.dec0 = nn.Sequential(*[MultiScaleNAFBlock(c0, multiscale_dw=False) for _ in range(dec_blocks[2])])

        self.ll_head = nn.Conv2d(c0, in_chn, kernel_size=3, padding=1, bias=True)
        self.hf_head = nn.Sequential(
            nn.Conv2d(c0 + in_chn * 3, c0, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(c0, in_chn * 6, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.hf_head[-1].weight)
        nn.init.zeros_(self.hf_head[-1].bias)
        self.aux_q_head = nn.Conv2d(c1, in_chn, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor):
        dwt = haar_dwt(x)
        x_ll, x_hf = dwt[:, :3], dwt[:, 3:]

        e0 = self.enc0(self.stem(x_ll))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        b3 = self.bottleneck(self.down3(e2))

        d2 = self.dec2(self.fuse2(self.up3(b3), e2))
        d1 = self.dec1(self.fuse1(self.up2(d2), e1))
        d0 = self.dec0(self.fuse0(self.up1(d1), e0))

        output_ll = x_ll + self.ll_head(d0)
        hf_gain, hf_res = self.hf_head(torch.cat((d0, x_hf), dim=1)).chunk(2, dim=1)
        x_hf_hat = (1.0 + torch.tanh(hf_gain)) * x_hf + hf_res
        x_stage1 = haar_iwt(torch.cat((output_ll, x_hf_hat), dim=1))

        aux_q = self.aux_q_head(d1) + F.avg_pool2d(x, kernel_size=4, stride=4) if self.training else None
        return output_ll, x_stage1, d0, d1, aux_q


class Stage2MultiScaleRefiner(nn.Module):
    """Full-resolution 4-scale spatial-spectral refiner (1/1 -> 1/8) with LayerNorm2d."""

    def __init__(self, in_chn: int = 3, s1_c0: int = 32, s1_c1: int = 64,
                 dims=(40, 80, 128, 176),
                 enc_blocks=(3, 3, 3), mid_blocks: int = 4, dec_blocks=(3, 3, 3),
                 d_state: int = 16, expand: float = 2.0):
        super().__init__()
        c0, c1, c2, c3 = dims

        # Level 0 (1/1 full resolution)
        self.stem = RepConv3x3(in_chn * 2 + s1_c0, c0)
        self.enc0 = nn.Sequential(*[MultiScaleNAFBlock(c0, use_rep=(i == 0), multiscale_dw=True) for i in range(enc_blocks[0])])
        self.down1 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1, bias=True)

        # Level 1 (1/2 resolution) coupled with Stage 1 d0
        self.s1_proj0 = nn.Conv2d(s1_c0, c1, kernel_size=1, bias=True)
        self.fuse_s1_0 = SKFusion(c1)
        self.enc1 = nn.Sequential(*[MultiScaleNAFBlock(c1, multiscale_dw=True) for _ in range(enc_blocks[1])])
        self.down2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=True)

        # Level 2 (1/4 resolution) coupled with Stage 1 d1
        self.s1_proj1 = nn.Conv2d(s1_c1, c2, kernel_size=1, bias=True)
        self.fuse_s1_1 = SKFusion(c2)
        self.enc2 = nn.Sequential(*[MultiScaleNAFBlock(c2, multiscale_dw=True) for _ in range(enc_blocks[2])])
        self.down3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=True)

        # Level 3 (1/8 Bottleneck): Dual-domain SSM + 2D FFT
        self.bottleneck = nn.Sequential(*[
            DualDomainSSMBlock(c3, axis=('horizontal' if i % 2 == 0 else 'vertical'),
                               d_state=d_state, expand=expand, use_fft=True)
            for i in range(mid_blocks)
        ])

        self.up3 = PixelShuffleUp(c3, c2)
        self.fuse2 = SKFusion(c2)
        self.dec2 = nn.Sequential(*[MultiScaleNAFBlock(c2, multiscale_dw=True) for _ in range(dec_blocks[0])])

        self.up2 = PixelShuffleUp(c2, c1)
        self.fuse1 = SKFusion(c1)
        self.dec1 = nn.Sequential(*[MultiScaleNAFBlock(c1, multiscale_dw=True) for _ in range(dec_blocks[1])])

        self.up1 = PixelShuffleUp(c1, c0)
        self.fuse0 = SKFusion(c0)
        self.dec0 = nn.Sequential(*[MultiScaleNAFBlock(c0, use_rep=(i == dec_blocks[2] - 1), multiscale_dw=True) for i in range(dec_blocks[2])])

        # Physical soft reconstruction: output = x_stage1 + K * x_hazy + B
        self.phys_head = nn.Conv2d(c0, in_chn * 2, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.phys_head.weight)
        nn.init.zeros_(self.phys_head.bias)

    def forward(self, x_hazy: torch.Tensor, x_stage1: torch.Tensor,
                s1_d0: torch.Tensor, s1_d1: torch.Tensor) -> torch.Tensor:
        s1_d0_up = F.interpolate(s1_d0, size=x_hazy.shape[-2:], mode='bilinear', align_corners=False)

        e0 = self.enc0(self.stem(torch.cat((x_stage1, x_hazy, s1_d0_up), dim=1)))
        e1 = self.enc1(self.fuse_s1_0(self.down1(e0), self.s1_proj0(s1_d0)))
        e2 = self.enc2(self.fuse_s1_1(self.down2(e1), self.s1_proj1(s1_d1)))
        b3 = self.bottleneck(self.down3(e2))

        d2 = self.dec2(self.fuse2(self.up3(b3), e2))
        d1 = self.dec1(self.fuse1(self.up2(d2), e1))
        d0 = self.dec0(self.fuse0(self.up1(d1), e0))

        k, b = self.phys_head(d0).chunk(2, dim=1)
        return x_stage1 + k * x_hazy + b


class FSRNet(nn.Module):
    """Frequency-Spatial Dual-Domain Dehazing Network (~6.13M params)."""

    def __init__(self, in_chn: int = 3,
                 s1_dims=(32, 64, 104, 144),
                 s1_enc_blocks=(2, 2, 3),
                 s1_mid_blocks: int = 4,
                 s1_dec_blocks=(3, 2, 2),
                 s2_dims=(40, 80, 128, 176),
                 s2_enc_blocks=(3, 3, 3),
                 s2_mid_blocks: int = 4,
                 s2_dec_blocks=(3, 3, 3),
                 d_state: int = 16,
                 expand: float = 2.0):
        super().__init__()
        self.stage1 = Stage1WaveletSSM(
            in_chn=in_chn, dims=s1_dims, enc_blocks=s1_enc_blocks,
            mid_blocks=s1_mid_blocks, dec_blocks=s1_dec_blocks,
            d_state=d_state, expand=expand,
        )
        self.stage2 = Stage2MultiScaleRefiner(
            in_chn=in_chn, s1_c0=s1_dims[0], s1_c1=s1_dims[1],
            dims=s2_dims, enc_blocks=s2_enc_blocks,
            mid_blocks=s2_mid_blocks, dec_blocks=s2_dec_blocks,
            d_state=d_state, expand=expand,
        )

    def switch_to_deploy(self):
        for m in self.modules():
            if isinstance(m, RepConv3x3):
                m.switch_to_deploy()

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        pad_h = (-h) % 16
        pad_w = (-w) % 16
        x_in = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect') if (pad_h or pad_w) else x

        output_ll, x_stage1, s1_d0, s1_d1, aux_q = self.stage1(x_in)
        output = self.stage2(x_in, x_stage1, s1_d0, s1_d1)

        if pad_h or pad_w:
            output = output[..., :h, :w]
            x_stage1 = x_stage1[..., :h, :w]

        return {
            'output': output,
            'stage1': x_stage1,
            'output_ll': output_ll,
            'aux_q': aux_q,
        }


if ARCH_REGISTRY is not None and 'FSRNet' not in getattr(ARCH_REGISTRY, '_obj_map', {}):
    ARCH_REGISTRY.register()(FSRNet)
