# DTC-KD: Dual-Teacher Collaborative Knowledge Distillation for Hyperspectral Pansharpening

Official code for the paper on **dual-teacher collaborative knowledge distillation**
for noise-robust hyperspectral pansharpening.

The framework trains two complementary teachers and distils their knowledge into a
lightweight student that is used at inference time:

```
                ┌─────────────────────┐
  noisy LRHS ──▶│  Noise-robust RCAN  │──┐
                └─────────────────────┘  │   fuse-mid feature
                                         ├──────────────▶  Student ◀── PAN
                ┌─────────────────────┐  │   decoder-D3 feature
  clean LRHS ──▶│  Reconstruction RCAN│──┘
                └─────────────────────┘
```

The student is **~4.5 M parameters** and reaches **97.8 %** of the noise-robust
teacher's PSNR on Pavia Center, while requiring about **1/34** of its MACs.
Both teachers are discarded after training.

---

## Repository layout

```
.
├── student_main.py          # entry point: student training
├── student_trainer.py       # distillation trainer (weight schedule, early stop)
├── teacher_main.py          # entry point: noise-robust teacher
├── teacher_clean_main.py    # entry point: reconstruction teacher (clean input)
├── teacher_trainer.py       # teacher trainer
├── models/
│   ├── student.py           # MobileNetV3-style student
│   ├── teacher.py           # RCAN teacher
│   ├── teacher_backbones.py # SwinIR / Restormer teachers (ablation)
│   └── backbones/
├── datasets/HSI.py          # .h5 dataset loader
├── utils/                   # metrics, sampling, optimisation helpers
├── configs/                 # YAML configs for the three benchmarks
└── tools/
    ├── eval_noise_conditions.py  # evaluation under synthetic noise
    ├── eval_variance.py          # 3-seed repeatability + per-image scores
    └── measure_complexity.py     # Params / MACs / latency
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate

# CUDA wheels (adjust the CUDA version to your driver)
pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.1.1 (CUDA 12.1), a single RTX 3090.

---

## Data

The loaders expect HDF5 files with the keys

| key | shape | meaning |
|---|---|---|
| `GT`  | (H, W, C) | high-resolution reference |
| `LMS` | (H, W, C) | upsampled low-resolution HS |
| `PAN` | (H, W)    | panchromatic image |
| `MS`  | (H, W, C) | multispectral fallback (optional) |

and are placed as

```
data/<Dataset>/Train_<Dataset>.h5
data/<Dataset>/Test_<Dataset>.h5
```

Configs for three benchmarks are provided:

| dataset | bands | spatial ratio | config prefix |
|---|---|---|---|
| Pavia Center | 102 | 4× | `Pavia_*` |
| Washington DC Mall | 191 | 4× | `WDC_*` |
| Botswana | 145 | 4× | `Botswana_*` |

If your files use the legacy `GT/HSI_up/LRHSI/RGB` keys, `datasets/HSI.py`
maps them automatically.

---

## Training

### Step 1 — noise-robust teacher (noisy LRHS input)

```bash
python teacher_main.py --config configs/Pavia_teacher.yml
```

### Step 2 — reconstruction teacher (clean LRHS input)

```bash
python teacher_clean_main.py --config configs/Pavia_teacher_clean.yml
```

### Step 3 — student distillation

```bash
python student_main.py --config configs/Pavia_student.yml \
    --resume_teacher       <path/to/noise_teacher.pth.tar> \
    --resume_teacher_clean <path/to/clean_teacher.pth.tar>
```

Early stopping is based on validation PSNR with a patience of 50 epochs.
The distilled student is the only model required at inference time.

### Weight schedule

The distillation loss uses a time-aware Sigmoid schedule:

```
t = 10 * (step / total_steps) - 5
w_HR(t) = w_end + (w_start - w_end) * sigmoid(-t)
```

| symbol | default | meaning |
|---|---|---|
| `w_nr` | 0.05 | constant weight of the noise-robust distillation term |
| `w_hr_start` | 0.01 | reconstruction weight at t = 0 |
| `w_hr_end` | 0.09 | reconstruction weight at t = total_steps |

All three are set in the `training:` block of every student config.

---

## Evaluation

```bash
# synthetic Gaussian noise, five metrics
python tools/eval_noise_conditions.py --model student --dataset pavia \
    --cfg configs/Pavia_student.yml --ckpt <path/to/student.pth.tar> --cases 1.1,1.4

# repeatability over three noise seeds (+ per-image scores)
python tools/eval_variance.py --dataset pavia --model student \
    --cfg configs/Pavia_student.yml --ckpt <ckpt> --sigma 0.3 --seeds 0 1 2

# complexity
python tools/measure_complexity.py
```

`--cases 1.1` denotes Gaussian noise with σ = 0.3 (1.2 → 0.5, 1.3 → 0.7, 1.4 → 0.9).

---

## Ablation

Swapping the teacher backbone is supported out of the box:

```bash
python teacher_main.py --config configs/Pavia_teacher_swinir.yml
python teacher_main.py --config configs/Pavia_teacher_restormer.yml
```

The student config also exposes:

| field | values | meaning |
|---|---|---|
| `teachers` | `both` / `clean_only` / `noisy_only` | which teacher supervises |
| `injection` | `paper` / `swap` / `mid_mid` / `d3_d3` / `single_clean` / `single_noisy` | where the teacher features are injected |

---

## Citation

If you find this code useful, please cite the corresponding paper.

## License

Released under the MIT License — see [LICENSE](LICENSE).

## Notes

- The datasets (Pavia Center, Washington DC Mall, Botswana) are **not** included
  and must be obtained from their original sources.
- All reported numbers were produced with a single RTX 3090 and the configs in
  `configs/`.
