# FSR-Net: A Coarse-to-Fine Image Dehazing Network with Frequency-Spatial Refinement

This is the official implementation of **FSR-Net: A Coarse-to-Fine Image Dehazing Network with Frequency-Spatial Refinement**.

Guangcheng Wang<sup>1</sup>, Xiaodong He<sup>1</sup>, Jifan Yang<sup>2</sup>, Ruifeng Gao<sup>1</sup>, Member, IEEE, Yipo Huang<sup>3</sup>, and Hancheng Zhu<sup>4</sup>, Member, IEEE

---

> **Abstract:** *State space models (SSMs), especially Mamba, have shown strong potential in image restoration due to their linear complexity and long-range modeling capability. However, haze degradation exhibits different characteristics across frequency and spatial domains: large-scale veiling effects mainly lie in low-frequency components, while residual detail degradation after reconstruction is spatially non-uniform. To address this, we propose FSR-Net, a two-stage dual-domain frequency-spatial dehazing network. In the first stage, an orthonormal Haar discrete wavelet decomposition guides a multi-scale U-Net combining decoupled axial selective state-space scans (AxialSS2D), spectral FFT gating, selective-kernel skip fusion (SKFusion), and multiplicative high-frequency subband refinement. In the second stage, a lightweight feature-coupled spatial refiner with re-parameterized convolutions (RepConv3x3) and physical soft reconstruction refines fine textures and global illumination consistency. Extensive experiments on synthetic and real-world benchmarks demonstrate that FSR-Net (~5.85M parameters, 17.36 GFLOPs at 256×256) achieves strong dehazing quality with high efficiency.*

---

## Repository Structure

```text
FSR-Net/
├── basicsr/
│   ├── archs/fsrnet_arch.py      # Official FSRNet architecture (Stage-1 wavelet-SSM + Stage-2 refiner)
│   ├── losses/fsr_loss.py        # Unified multi-domain frequency-spatial supervision loss
│   ├── models/fsrnet_model.py    # Dataset-agnostic BasicSR model wrapper
│   └── utils/dehaze_util.py      # Unified pairing, checkpoint extraction, and evaluation metrics
├── scripts/
│   └── verify_fsrnet.py          # Architecture, DWT/IWT roundtrip, deploy fusion & checkpoint check
├── train.py                      # Unified dataset-agnostic training entry point
├── inference.py                  # Unified inference & evaluation entry point (TTA / tiled / deploy)
└── psnr_ssim.py                  # Standalone RGB / Y-channel / LPIPS evaluation script
```

---

## Dependencies and Installation

Tested on Ubuntu Linux with NVIDIA GPUs (`Python 3.10`, `PyTorch 2.6.0`, `CUDA 12.4`). `mamba_ssm` is optional and used automatically on CUDA when installed; otherwise `AxialSS2D` falls back cleanly to pure PyTorch.

```bash
git clone https://github.com/yoimiya2004/FSR-Net.git
cd FSR-Net
conda create -n fsrnet python=3.10 -y
conda activate fsrnet
pip install -r requirements.txt
pip install -e .
```

Quick sanity check:

```bash
python scripts/verify_fsrnet.py
```

---

## Training

`train.py` uses one shared model and training pipeline across all datasets. Use `--preset` for standard benchmark defaults or override any hyperparameter directly via CLI arguments.

### RESIDE-6K

```bash
python train.py --preset reside6k \
  --train-hazy /path/to/RESIDE-6K/train/hazy \
  --train-gt   /path/to/RESIDE-6K/train/GT \
  --val-hazy   /path/to/RESIDE-6K/test/hazy \
  --val-gt     /path/to/RESIDE-6K/test/GT \
  --out-dir    experiments/fsrnet_reside6k
```

### Haze4K

```bash
python train.py --preset haze4k \
  --train-hazy /path/to/Haze4K/train/haze \
  --train-gt   /path/to/Haze4K/train/clean \
  --val-hazy   /path/to/Haze4K/test/haze \
  --val-gt     /path/to/Haze4K/test/clean \
  --out-dir    experiments/fsrnet_haze4k
```

### O-HAZE & NH-HAZE

```bash
# O-HAZE (high-resolution outdoor pairs, evaluated at 1600x1200)
python train.py --preset ohaze \
  --train-hazy /path/to/OHAZE/train/hazy \
  --train-gt   /path/to/OHAZE/train/GT \
  --val-hazy   /path/to/OHAZE/test/hazy \
  --val-gt     /path/to/OHAZE/test/GT \
  --out-dir    experiments/fsrnet_ohaze

# NH-HAZE (non-homogeneous haze pairs)
python train.py --preset nhhaze \
  --train-hazy /path/to/NHHAZE/train/hazy \
  --train-gt   /path/to/NHHAZE/train/GT \
  --val-hazy   /path/to/NHHAZE/test/hazy \
  --val-gt     /path/to/NHHAZE/test/GT \
  --out-dir    experiments/fsrnet_nhhaze
```

Fine-tuning from an existing checkpoint (`--init-ckpt`) or resuming (`--resume`) works identically on any paired folder with `--pair-mode auto`.

---

## Inference & Evaluation

Restore images and optionally compute RGB PSNR/SSIM, Y-channel PSNR/SSIM, and LPIPS against `--gt`:

```bash
python inference.py \
  -i /path/to/hazy \
  -g /path/to/gt \
  -w /path/to/best_ema.pth \
  -o results/fsrnet_eval \
  --deploy
```

Optional flags:
- `--tta`: enable horizontal-flip test-time augmentation
- `--deploy`: fold `RepConv3x3` branches for faster inference
- `--tile-size 512`: tiled inference for ultra-high-resolution inputs
- `--resize-to 1600,1200`: resize inputs/references before inference (e.g., O-HAZE)

---

## Pretrained Results & Weights

FSR-Net weights and evaluation results are available via [Baidu Netdisk: FSR-Net_Results](https://pan.baidu.com/s/1EKZZ_ZpodAxar64uG6TTJg?pwd=iw5y) (extraction code: `iw5y`).

---

## Acknowledgments

This project builds on [WDMamba](https://github.com/SunJ000/WDMamba), [BasicSR](https://github.com/XPixelGroup/BasicSR), and [Wave-Mamba](https://github.com/AlexZou14/Wave-Mamba). We thank their authors for making their work available.
