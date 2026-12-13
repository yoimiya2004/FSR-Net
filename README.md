# FSR-Net: A Coarse-to-Fine Image Dehazing Network with Frequency-Spatial Refinement

[![IEEE OJID](https://img.shields.io/badge/IEEE%20OJID-Early%20Access%20(2026)-00629B.svg)](https://ieeexplore.ieee.org/document/11802962)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FOJID.2026.3754676-blue.svg)](https://doi.org/10.1109/OJID.2026.3754676)
[![License: CC BY 4.0](https://img.shields.io/badge/Open%20Access-CC%20BY%204.0-brightgreen.svg)](https://creativecommons.org/licenses/by/4.0/)

This is the official implementation of **FSR-Net: A Coarse-to-Fine Image Dehazing Network with Frequency-Spatial Refinement**, published in *IEEE Open Journal on Immersive Displays* (Early Access), pp. 1–13, Nov. 2026 ([IEEE Xplore](https://ieeexplore.ieee.org/document/11802962) | [DOI](https://doi.org/10.1109/OJID.2026.3754676)).

Guangcheng Wang<sup>1</sup>, Xiaodong He<sup>1</sup>, Jifan Yang<sup>2</sup>, Ruifeng Gao<sup>1</sup>, Member, IEEE, Yipo Huang<sup>3</sup>, and Hancheng Zhu<sup>4</sup>, Member, IEEE


---

> **Abstract:** *Images captured under hazy conditions suffer from severe contrast degradation, detail blurring, color distortion, and visibility loss, which not only significantly impair high-level vision tasks but also degrade the visual quality and perceptual experience in immersive display applications such as interactive displays, virtual and augmented reality, and 3D content. As immersive display systems increasingly require high-definition, form-factor-independent, and reliable visual information, image dehazing becomes a critical enabling technology for stable and trustworthy perception in such display environments. To this aim, this paper proposes FSR-Net, a novel two-stage dehazing framework that leverages coarse frequency-domain restoration as a strong prior to guide subsequent spatial-domain fine refinement. Specifically, a frequency-domain coarse restoration module is designed to suppress large-scale haze, in which a lightweight direction-alternating Mamba block adopts alternating bidirectional scanning to reduce directional redundancy and introduces local channel interaction to compensate for the limited local modeling of standard Mamba. The coarse restored result is then fed into a spatial-domain fine restoration module, where an asymmetric dual-branch network with a learnable spatial fusion mask adaptively combines local details and global context under the guidance of the frequency prior. Extensive experiments on synthetic and real-world datasets show that FSR-Net achieves a favorable balance between restoration quality and computational efficiency, demonstrating its potential to provide high-quality visual content for immersive display and related vision applications.*

---

## Repository Structure

```text
FSR-Net/
├── basicsr/
│   ├── archs/fsrnet_arch.py     
│   ├── losses/fsr_loss.py        
│   ├── models/fsrnet_model.py    
│   └── utils/dehaze_util.py      
├── scripts/
│   ├── model_soup.py
│   └── verify_fsrnet.py          
├── train.py                    
├── inference.py                  
└── psnr_ssim.py                 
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
# O-HAZE (high-resolution outdoor pairs, evaluated at 1600x1200; initialized from RESIDE-6K)
python train.py --preset ohaze \
  --init-ckpt /path/to/reside6k_best_ema.pth \
  --train-hazy /path/to/OHAZE/train/hazy \
  --train-gt   /path/to/OHAZE/train/GT \
  --val-hazy   /path/to/OHAZE/test/hazy \
  --val-gt     /path/to/OHAZE/test/GT \
  --out-dir    experiments/fsrnet_ohaze

# NH-HAZE (non-homogeneous haze pairs, native 1600x1200; initialized from RESIDE-6K)
python train.py --preset nhhaze \
  --init-ckpt /path/to/reside6k_best_ema.pth \
  --train-hazy /path/to/NHHAZE/train/hazy \
  --train-gt   /path/to/NHHAZE/train/GT \
  --val-hazy   /path/to/NHHAZE/test/hazy \
  --val-gt     /path/to/NHHAZE/test/GT \
  --out-dir    experiments/fsrnet_nhhaze
```

Fine-tuning from an existing checkpoint (`--init-ckpt`) or resuming (`--resume`) works identically on any paired folder with `--pair-mode auto`.

### Model Soup (Zero-Overhead Weight Averaging)

```bash
python scripts/model_soup.py \
  --ckpts experiments/fsrnet_reside6k/checkpoints/best_ema.pth experiments/fsrnet_reside6k/checkpoints/latest.pth \
  --weights 0.8 0.2 \
  -o experiments/fsrnet_reside6k/checkpoints/soup_best_ema.pth
```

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

## Benchmark Results

Unified `FSRNet` (`6.13M` Parameters, `20.47G` MACs at `256×256`):

| Dataset | Setting | RGB PSNR (dB) ↑ | RGB SSIM ↑ | Y PSNR (dB) ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|---:|
| **Haze4K** | Single Model | 34.98 | 0.9891 | 35.21 | 0.0077 |
| **Haze4K** | + 2× H-Flip TTA | **35.02** | **0.9892** | **35.25** | **0.0077** |
| **RESIDE-6K** | Single Model | 32.33 | 0.9721 | 32.73 | 0.0212 |
| **RESIDE-6K** | + 2× H-Flip TTA | **32.46** | **0.9724** | **32.86** | **0.0210** |
| **O-HAZE** (`1600×1200`) | Single Model | 27.20 | 0.8701 | 27.91 | **0.1491** |
| **O-HAZE** (`1600×1200`) | + 2× H-Flip TTA | **27.22** | **0.8703** | **27.93** | 0.1492 |
| **NH-HAZE** (`1600×1200`) | Single Model | 20.61 | 0.7031 | 21.04 | 0.2907 |
| **NH-HAZE** (`1600×1200`) | + 2× H-Flip TTA | **20.63** | **0.7036** | **21.06** | **0.2902** |

*Note: On Haze4K, the single model achieves `29.81 dB` (Outdoor) and `40.15 dB` (Indoor; `40.25 dB` with TTA). On RESIDE-6K, it achieves `34.28 dB` (Outdoor) and `30.39 dB` (Indoor).*

---

## Pretrained Results & Weights

FSR-Net weights and evaluation results are available via [Baidu Netdisk: FSR-Net_Results](https://pan.baidu.com/s/1EKZZ_ZpodAxar64uG6TTJg?pwd=iw5y) (extraction code: `iw5y`).

---

## Citation

If you find this work helpful in your research, please consider citing our paper:

```bibtex
@ARTICLE{11802962,
  author={Wang, Guangcheng and He, Xiaodong and Yang, Jifan and Gao, Ruifeng and Huang, Yipo and Zhu, Hancheng},
  journal={IEEE Open Journal on Immersive Displays}, 
  title={FSR-Net: A Coarse-to-Fine Image Dehazing Network with Frequency-Spatial Refinement}, 
  year={2026},
  volume={},
  number={},
  pages={1-13},
  keywords={Modeling;Image dehazing;Frequency;PSNR;Modules (abstract algebra);Conferences;Educational institutions;Color;Computers;Visualization;Image enhancement;immersive displays;frequency-domain restoration;spatial-domain refinement;direction-alternating Mamba;two-stage framework},
  doi={10.1109/OJID.2026.3754676}}
```

---

## Acknowledgments

This project builds on [WDMamba](https://github.com/SunJ000/WDMamba), [BasicSR](https://github.com/XPixelGroup/BasicSR), and [Wave-Mamba](https://github.com/AlexZou14/Wave-Mamba). We thank their authors for making their work available.
