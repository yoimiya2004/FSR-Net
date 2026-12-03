"""Architecture, wavelet roundtrip, re-parameterization, and optional checkpoint verification for FSR-Net."""
import argparse
import time
import torch

from basicsr.archs.fsrnet_arch import FSRNet, haar_dwt, haar_iwt
from basicsr.utils.dehaze_util import extract_state_dict


def main():
    p = argparse.ArgumentParser(description='Verify FSR-Net integrity and optional checkpoint compatibility')
    p.add_argument('--ckpt', type=str, default='', help='Optional checkpoint path to test strict_load')
    p.add_argument('--profile', action='store_true', help='Benchmark 256x256 forward latency')
    p.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    args = p.parse_args()

    device = torch.device(args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu')
    model = FSRNet().to(device).eval()

    n_params = sum(param.numel() for param in model.parameters())
    print(f'FSRNet params: {n_params:,} ({n_params / 1e6:.3f}M)')

    # 1. Haar DWT <-> IWT orthonormal roundtrip check
    x_test = torch.randn(2, 3, 64, 64, device=device)
    dwt_err = (haar_iwt(haar_dwt(x_test)) - x_test).abs().max().item()
    assert dwt_err < 1e-5, f'Haar DWT/IWT roundtrip error too high: {dwt_err}'
    print(f'Haar DWT/IWT max roundtrip error: {dwt_err:.2e}')

    # 2. Optional strict checkpoint load verification
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        sd = extract_state_dict(ckpt)
        model.load_state_dict(sd, strict=True)
        print(f'Strict checkpoint load succeeded ({len(sd)} tensors): {args.ckpt}')

    # 3. Forward pass on multiple resolutions (including non-multiple-of-16)
    with torch.no_grad():
        for h, w in [(64, 64), (50, 74)]:
            inp = torch.rand(1, 3, h, w, device=device)
            out = model(inp)['output']
            assert out.shape == inp.shape and torch.isfinite(out).all()
            print(f'Forward check {(h, w)} -> {tuple(out.shape)} OK')

        # 4. RepConv3x3 switch_to_deploy equivalence check
        ref_inp = torch.rand(1, 3, 64, 64, device=device)
        out_train_rep = model(ref_inp)['output'].clone()
        model.switch_to_deploy()
        out_deploy = model(ref_inp)['output']
        deploy_err = (out_train_rep - out_deploy).abs().max().item()
        assert deploy_err < 1e-4, f'RepConv deploy mismatch: {deploy_err}'
        print(f'RepConv3x3 switch_to_deploy max diff: {deploy_err:.2e}')

        if args.profile:
            bench_inp = torch.rand(1, 3, 256, 256, device=device)
            for _ in range(3):
                _ = model(bench_inp)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
            iters = 20 if device.type == 'cuda' else 5
            for _ in range(iters):
                _ = model(bench_inp)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            ms = 1000.0 * (time.time() - t0) / iters
            print(f'Profile 256x256 on {device}: {ms:.2f} ms/iter')


if __name__ == '__main__':
    main()
