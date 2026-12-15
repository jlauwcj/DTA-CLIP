# DTA-CLIP: Decoupled Temporal Adaptation CLIP for Generalizable Video Action Recognition

[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.0%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation of **"DTA-CLIP: Decoupled Temporal Adaptation CLIP for Generalizable Video Action Recognition"**.

**Authors:** Leyao Zhang¹, Changji Wen¹\*, Zhuozhen Niu¹, Yaqi Shi¹, Bingbing Duan¹, Mingqi Li², Siyang Li¹, Yanfeng Lu³, Hengqiang Su¹\*

¹ *College of Information Technology, Jilin Agricultural University, Changchun, China*  
² *Midea Group AI Research Institute, Midea Group (Shanghai) Co., Ltd., Shanghai, China*  
³ *Institute of Automation, Chinese Academy of Sciences, Beijing, China*  
\* *Corresponding authors: `changjiw@jlau.edu.cn`, `suhengqiang@jlau.edu.cn`*

---

## Overview

Adapting frozen CLIP models to video action recognition faces a fundamental trade-off between **directional temporal reasoning** and **cross-domain zero-shot generalization**, driven by three bottlenecks: visual-positional scale mismatch, semantic motion smoothing, and cross-task gradient interference.

**DTA-CLIP** breaks this trade-off on a completely frozen CLIP ViT-B/16 backbone (**39M** trainable parameters) via three decoupled designs:

1. **Scale-Aligned Temporal Decoder (SATD)**: Combines pre-decoding **Scale-Aware Positional Encoding (SAPE)**—which standardizes deep ViT patch variance prior to adding factorized 1D temporal and 2D spatial sinusoidal encodings—with **Text-Conditioned Queries (TCQ)** to restore frame-order sensitivity and redirect attention from static backgrounds to foreground action entities.
2. **Motion Difference Branch (MDB)**: Runs in parallel with SATD as a first-order temporal high-pass filter over adjacent-frame patch residuals, denoised via $3\times3$ depthwise spatial convolution and aggregated with temporal attention pooling and an independent gate $\tanh(\gamma_2)$.
3. **Dual-Track Gradient Decoupling & FGC Routing**: Applies boundary gradient scaling $\mathcal{G}(\cdot,\alpha)$ across closed-set ($\alpha, \alpha_s$) and open-world (**Fine-Grained Contrastive, FGC**, $\alpha_c$) pathways, paired with a **Cosine Feature Distillation Anchor** ($\mathcal{L}_{\mathrm{Distill}}$) against the unmodified frozen CLIP encoder.

<!-- Uncomment after placing Figure 3 in assets/architecture.png
<p align="center">
  <img src="assets/architecture.png" width="95%" alt="DTA-CLIP Overall Architecture"/>
</p>
-->

---

## Main Results

All results are obtained on a frozen **CLIP ViT-B/16** backbone using raw category templates without external LLM-generated prompts.

### 1. Fully-Supervised Action Recognition

| Benchmark | Frames (View) | Top-1 (%) | Top-5 (%) | GFLOPs | Zero-Shot Capable |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kinetics-400** | $8 \times 4 \times 3$ | **83.2** | 96.1 | 171 | Yes |
| **Kinetics-400** | $32 \times 4 \times 3$ | **84.4** | 96.7 | 676 | Yes |
| **Something-Something V2** | $8 \times 1 \times 3$ | **67.5** | — | — | Yes |
| **Something-Something V2** | $32 \times 1 \times 3$ | **70.2** | — | — | Yes |

### 2. Zero-Shot, Base-to-New, Few-Shot & Geometry Preservation

| Evaluation Protocol | Benchmark | Metric | DTA-CLIP (Frozen Backbone) |
| :--- | :--- | :--- | :---: |
| **Zero-Shot Transfer** (K400 $\rightarrow$ Target) | UCF-101 | Top-1 (%) | **80.7 ± 1.4** |
| **Zero-Shot Transfer** (K400 $\rightarrow$ Target) | HMDB-51 | Top-1 (%) | **52.3 ± 1.3** |
| **Base-to-New Generalization** | HMDB-51 / UCF-101 | Avg. Base / Novel / HM (%) | 83.0 / 64.1 / **72.3** |
| **Few-Shot Adaptation** ($K \in \{2,4,8,16\}$) | HMDB-51 / UCF-101 | Overall Avg. Top-1 (%) | **75.1** |
| **Semantic Geometry Preservation** | UCF-101 (101 classes) | CKA / Top-10 Retention / RSA | **0.92** / **0.72** / **0.949** |

---

## Repository Structure

```text
DTA-CLIP/
├── main.py                 # Main training and evaluation entry point
├── models_adapter.py       # DTACLIP, VisionTransformer, grad_scale, FGC & dual-head tracks
├── utils.py                # Tokenization, raw label loading, MLM masking, KL loss & checkpoints
├── configs.py              # Dataset split paths and CLIP ViT-B/16 checkpoint path
├── simple_tokenizer.py     # CLIP BPE tokenizer
├── modules/
│   ├── __init__.py
│   ├── satd.py             # Scale-Aligned Temporal Decoder (SAPE + TCQ + Decoder layers)
│   └── mdb.py              # Motion Difference Branch (MDB)
├── video_dataset/          # Video loading, frame sampling, and spatiotemporal transforms
├── scripts/
│   ├── k400.sh             # Kinetics-400 fully-supervised & zero-shot source training
│   └── ssv2.sh             # Something-Something V2 fully-supervised training
├── requirements.txt        # Clean Python dependencies
└── README.md
```

---

## Environment Setup

Our experiments are conducted on a single **NVIDIA RTX 5090 GPU** with **Python 3.12**, **CUDA 12.8**, and **PyTorch 2.9.0**.

### 1. Create Conda Environment

```bash
conda create -n dtaclip python=3.12 -y
conda activate dtaclip
```

### 2. Install PyTorch (CUDA 12.8)

```bash
pip install torch==2.9.0+cu128 torchvision==0.24.0+cu128 torchaudio==2.9.0 \
    --extra-index-url https://download.pytorch.org/whl/cu128
```

*(For users in Mainland China, you can accelerate installation via the Tsinghua PyPI mirror:)*

```bash
pip install torch==2.9.0+cu128 torchvision==0.24.0+cu128 torchaudio==2.9.0 \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    -i https://pypi.tuna.tsinghua.edu.cn/simple --default-timeout=1000
```

### 3. Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

---

## Data & Pre-trained Backbone Preparation

1. **Pre-trained CLIP ViT-B/16**: Download the official OpenAI CLIP ViT-B/16 TorchScript checkpoint (`ViT-B-16.pt`) and set `CLIP_VIT_B16_PATH` in `configs.py`.
2. **Video Datasets**: Prepare [Kinetics-400](https://www.deepmind.com/open-source/kinetics), [Something-Something V2](https://developer.qualcomm.com/software/ai-datasets/something-something), [UCF-101](https://www.crcv.ucf.edu/data/UCF101.php), and [HMDB-51](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/), and configure `TRAIN_LIST` / `VAL_LIST` in `configs.py`.
3. **Label & MLM Files**: Prepare the raw category CSV (columns: `id,name` or `id,name,prompt1,...`) and MLM vocabulary file (`word index` per line), then update the path variables at the top of `scripts/k400.sh` and `scripts/ssv2.sh`.

---

## Training & Evaluation

### Kinetics-400 (Fully-Supervised & Zero-Shot Source)

Trains for 12 epochs with $\alpha=1.0$, $\alpha_s=0.5$, $\alpha_c=0.1$, $\lambda_1=0.5$ (`--lambda_mlm`), and $\lambda_2=2.0$ (`--lambda_distill`), enabling SATD (SAPE + TCQ) and FGC routing:

```bash
bash scripts/k400.sh
```

### Something-Something V2 (Directional Motion Recognition)

Trains for 50 epochs with $\alpha=\alpha_s=0.3$, enabling SATD (SAPE) and MDB (`--use_mdb`):

```bash
bash scripts/ssv2.sh
```

> **32-Frame Training**: Set `NUM_FRAMES=32` at the top of `scripts/k400.sh` or `scripts/ssv2.sh`. If GPU memory is limited, lower `BATCH_SIZE` and increase `ACCUM_STEPS` to keep `BATCH_SIZE * ACCUM_STEPS = 32` (the effective learning rate scales automatically with effective batch size).

### Evaluation Only

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --model dta_clip_vit_b16 \
    --dataset ssv2 \
    --data_root_val /path/to/ssv2/videos \
    --label_csv /path/to/labels/something_v2_labels.csv \
    --mlm_label /path/to/labels/ssv2_mlm_labels.txt \
    --num_frames 8 \
    --num_spatial_views 3 \
    --num_temporal_views 1 \
    --use_mdb \
    --eval_only \
    --resume /path/to/checkpoint_best.pth
```

### Key CLI Hyperparameters

| Argument | Paper Symbol | Default | Description |
| :--- | :---: | :---: | :--- |
| `--num_queries` | $M$ | `8` | Number of learnable entity slots in SATD |
| `--satd_layers` | $L$ | `2` | Number of stacked Transformer decoder layers in SATD |
| `--sape_type` | SAPE | `sincos` | Pre-decoding positional encoding (`sincos` or `learnable`) |
| `--use_tcq` | TCQ | `False` | Enable Text-Conditioned Queries |
| `--use_mdb` | MDB | `False` | Enable Motion Difference Branch |
| `--use_fgc` | FGC | `False` | Enable Fine-Grained Contrastive routing |
| `--alpha` | $\alpha$ | `0.3` | Boundary gradient scaling for temporal branches |
| `--alpha_s` | $\alpha_s$ | `alpha` | Boundary gradient scaling for the spatial head |
| `--alpha_c` | $\alpha_c$ | `0.1` | Boundary gradient scaling for open-world FGC routing |
| `--lambda_mlm` | $\lambda_1$ | `0.5` | Weight of Masked Language Modeling loss $\mathcal{L}_{\mathrm{MLM}}$ |
| `--lambda_distill` | $\lambda_2$ | `2.0` | Weight of cosine feature distillation anchor $\mathcal{L}_{\mathrm{Distill}}$ |

---

## Citation

If you find this work useful for your research, please consider citing:

```bibtex
@article{zhang2026dtaclip,
  title={DTA-CLIP: Decoupled Temporal Adaptation CLIP for Generalizable Video Action Recognition},
  author={Zhang, Leyao and Wen, Changji and Niu, Zhuozhen and Shi, Yaqi and Duan, Bingbing and Li, Mingqi and Li, Siyang and Lu, Yanfeng and Su, Hengqiang},
  journal={Applied Soft Computing},
  year={2026}
}
```

---

## Acknowledgements

This codebase builds upon [OpenAI CLIP](https://github.com/openai/CLIP), [MAE](https://github.com/facebookresearch/mae), [ST-Adapter](https://github.com/linziyi96/st-adapter), and [M²-CLIP](https://github.com/wmn7/M2-CLIP). We thank the authors for releasing their implementations.
