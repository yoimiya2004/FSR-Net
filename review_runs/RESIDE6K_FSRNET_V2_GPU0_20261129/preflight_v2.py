"""Preflight complexity, equivalence, memory, gradient, and throughput verification for FSRNetV2."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')

import torch
import torch.nn.functional as F
from fvcore.nn import FlopCountAnalysis

ROOT = Path('/home/hexiaodong/code/FSR-Net_revision_20261027')
sys.path.insert(0, str(ROOT))

from basicsr.archs import build_network
from basicsr.archs.fsrnet_v2_arch import haar_dwt, haar_iwt, RepConv3x3, AxialSS2D


class TensorOut(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)['output']


class AxialScanCounter:
    """Analytical Mamba cost using the repo's VMamba convention (one FMA = one FLOP)."""

    def __init__(self, model):
        self.handles = []
        self.reset()
        for module in model.modules():
            if isinstance(module, AxialSS2D):
                self.handles.append(module.register_forward_pre_hook(self._hook))

    def reset(self):
        self.x_proj = 0
        self.dt_proj = 0
        self.scan = 0
        self.calls = 0

    def _hook(self, module, inputs):
        x = inputs[0]
        b, _, h, w = x.shape
        if module.axis == 'horizontal':
            b_eff, seq_len = b * h, w
        else:
            b_eff, seq_len = b * w, h
        directions = 2
        d_inner = module.d_inner
        d_state = module.d_state
        dt_rank = module.dt_rank
        self.calls += 1
        self.x_proj += b_eff * directions * seq_len * d_inner * (dt_rank + 2 * d_state)
        self.dt_proj += b_eff * directions * seq_len * dt_rank * d_inner
        scan_width = directions * d_inner
        self.scan += 9 * b_eff * seq_len * scan_width * d_state + b_eff * seq_len * scan_width

    def close(self):
        for h in self.handles:
            h.remove()


def profile_model(cfg):
    device = torch.device('cuda:0')
    model = build_network(cfg).to(device).eval()
    wrapped = TensorOut(model)
    sample = torch.randn(1, 3, 256, 256, device=device)

    counter = AxialScanCounter(model)
    flops = FlopCountAnalysis(wrapped, sample)
    flops.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    raw = int(flops.total())
    counter.reset()
    with torch.no_grad():
        wrapped(sample)
    scan_flops = int(counter.scan)
    corrected = raw + scan_flops
    calls = counter.calls
    counter.close()

    params_total = sum(p.numel() for p in model.parameters())
    params_s1 = sum(p.numel() for p in model.stage1.parameters())
    params_s2 = sum(p.numel() for p in model.stage2.parameters())

    # Inference latency on 256x256, 400x400, 620x460
    lat = {}
    for shape in ((1, 3, 256, 256), (1, 3, 400, 400), (1, 3, 460, 620)):
        inp = torch.randn(*shape, device=device)
        with torch.no_grad():
            for _ in range(5):
                y = model(inp)['output']
                assert y.shape == inp.shape and torch.isfinite(y).all()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(20):
                _ = model(inp)['output']
            torch.cuda.synchronize(device)
        lat[f'{shape[2]}x{shape[3]}'] = (time.perf_counter() - t0) * 1000.0 / 20.0

    # Training step speed & VRAM in fp32 vs bf16
    train_stats = {}
    for use_bf16, bs in ((False, 8), (True, 16), (True, 8)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4)
        xb = torch.rand(bs, 3, 256, 256, device=device)
        yb = torch.rand(bs, 3, 256, 256, device=device)
        try:
            for step_i in range(4):
                if step_i == 1:
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    res = model(xb)
                    loss = F.l1_loss(res['output'], yb) + 0.2 * F.l1_loss(res['stage1'], yb)
                    if res['aux_q'] is not None:
                        loss = loss + 0.1 * F.l1_loss(res['aux_q'], F.avg_pool2d(yb, 4))
                loss.backward()
                grad_ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                assert grad_ok, "Non-finite gradients!"
                opt.step()
            torch.cuda.synchronize(device)
            dt = (time.perf_counter() - t0) / 3.0
            mem_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            train_stats[f"bf16={use_bf16}_bs={bs}"] = {
                'sec_per_step': dt,
                'peak_mem_gib': mem_gib,
                'grad_ok': True,
            }
        except RuntimeError as e:
            train_stats[f"bf16={use_bf16}_bs={bs}"] = {'error': str(e)}
        del opt, xb, yb
        torch.cuda.empty_cache()

    # Check Haar DWT/IWT exactness & RepConv deploy equivalence
    test_x = torch.randn(2, 3, 128, 128, device=device)
    dwt_err = float((haar_iwt(haar_dwt(test_x)) - test_x).abs().max())

    model.eval()
    rep_mod = RepConv3x3(40, 40).to(device).eval()
    rep_in = torch.randn(2, 40, 32, 32, device=device)
    with torch.no_grad():
        rm1 = rep_mod(rep_in).clone()
    rep_mod.switch_to_deploy()
    with torch.no_grad():
        rm2 = rep_mod(rep_in).clone()
    rep_mod_err = float((rm1 - rm2).abs().max())

    test_img = torch.rand(1, 3, 128, 128, device=device)
    with torch.no_grad():
        y_train_mode = model(test_img)['output'].clone()
    model.switch_to_deploy()
    with torch.no_grad():
        y_deploy_mode = model(test_img)['output'].clone()
    rep_err = float((y_train_mode - y_deploy_mode).abs().max())

    return {
        'params_total': params_total,
        'params_m': params_total / 1e6,
        'params_stage1_m': params_s1 / 1e6,
        'params_stage2_m': params_s2 / 1e6,
        'raw_fvcore_gflops': raw / 1e9,
        'scan_gflops': scan_flops / 1e9,
        'corrected_gflops_256': corrected / 1e9,
        'axial_scan_calls': calls,
        'inference_latency_ms': lat,
        'train_benchmark': train_stats,
        'haar_roundtrip_max_err': dwt_err,
        'repconv_module_max_err': rep_mod_err,
        'repconv_deploy_max_err': rep_err,
    }


def main():
    cfg = {'type': 'FSRNetV2'}
    out = profile_model(cfg)
    print(json.dumps(out, indent=2))
    out_path = Path(__file__).resolve().parent / 'preflight_v2.json'
    out_path.write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
