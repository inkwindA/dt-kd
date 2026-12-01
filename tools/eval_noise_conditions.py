#!/usr/bin/env python3
"""Evaluate a trained model under every noise condition reported in the paper.

Covers the table layout from the manuscript (Table 1 / 2 for Pavia, Table 4 for
WDC):

    Case 1.1  Gaussian  sigma = 0.3  (trained condition)
    Case 1.2  Gaussian  sigma = 0.5  (unseen)
    Case 1.3  Gaussian  sigma = 0.7  (unseen)
    Case 1.4  Gaussian  sigma = 0.9  (unseen)
    Case 2    Gaussian + impulse
    Case 3    Gaussian + stripe
    Case 4    Gaussian + deadline
    Case 5    mixed (all of the above)

For each condition it reports PSNR / SSIM / SAM / ERGAS / CC, so the row can be
dropped straight into the manuscript table ("Ours").

Usage:
    python tools/eval_noise_conditions.py --model student --ckpt <path>
    python tools/eval_noise_conditions.py --model rcan    --ckpt <path> --dataset wdc
    python tools/eval_noise_conditions.py --model student --ckpt <path> --json out.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import models  # noqa: E402
import utils  # noqa: E402
from datasets.HSI import add_noise, add_noise_impulse, _add_noise_stripe, Deadline  # noqa: E402
from models.teacher_backbones import build_teacher  # noqa: E402
from teacher_trainer import calculate_ssim  # noqa: E402

DATASETS = {
    "wdc": {
        "test": "data/WDC/Test_WDC.h5",
        "config": "configs/WDC_teacher.yml",
        "student_config": "configs/WDC_student.yml",
    },
    "pavia": {
        "test": "data/Pavia/Test_Pavia.h5",
        "config": "configs/Pavia_teacher.yml",
        "student_config": "configs/Pavia_student.yml",
    },
    "botswana": {
        "test": "data/Botswana/Test_Botswana.h5",
        "config": "configs/Botswana_teacher.yml",
        "student_config": "configs/Botswana_student.yml",
    },
}
CONFIGS = {
    "rcan": "configs/WDC_teacher.yml",
    "swinir": "configs/WDC_teacher_swinir.yml",
    "restormer": "configs/WDC_teacher_restormer.yml",
    "student": "configs/WDC_student.yml",
}


def d2n(c):
    ns = argparse.Namespace()
    for k, v in c.items():
        setattr(ns, k, d2n(v) if isinstance(v, dict) else v)
    return ns


def standard(X):
    X = np.copy(X).astype(np.float32)
    for i in range(X.shape[0]):
        X[i] = (X[i] - X[i].min()) / (X[i].max() - X[i].min())
    return X


# ---------------------------------------------------------------------------
# noise conditions (parameters follow the values used in the dataset code)
# ---------------------------------------------------------------------------
def gaussian(img, sigma):
    return add_noise(img.clone(), sigma)


def case(name, fn):
    return name, fn


def on3d(fn):
    """The impulse/stripe/deadline helpers expect (C, H, W); wrap for (1, C, H, W)."""
    def wrapper(x):
        return fn(x[0]).unsqueeze(0)
    return wrapper


def mixed(img):
    y = add_noise_impulse(img[0], 0.2)
    y = _add_noise_stripe(y, 0.15, 0.30)
    y = Deadline(y, 0.25, 0.45)
    return y.unsqueeze(0)


def build_cases():
    return [
        # sigma is interpreted directly as the standard deviation
        case("1.1_gaussian_s0.3", lambda x: gaussian(x, 0.30)),
        case("1.2_gaussian_s0.5", lambda x: gaussian(x, 0.50)),
        case("1.3_gaussian_s0.7", lambda x: gaussian(x, 0.70)),
        case("1.4_gaussian_s0.9", lambda x: gaussian(x, 0.90)),
        case("2_gaussian+impulse", on3d(lambda x: add_noise_impulse(x, 0.2))),
        case("3_gaussian+stripe", on3d(lambda x: _add_noise_stripe(x, 0.15, 0.30))),
        case("4_gaussian+deadline", on3d(lambda x: Deadline(x, 0.25, 0.45))),
        case("5_mixed", mixed),
    ]


def load_model(kind: str, ckpt: str | None, device: str, cfg_path: str | None = None):
    cfg = d2n(yaml.safe_load(open(ROOT / (cfg_path or CONFIGS[kind]))))
    cfg.device = torch.device(device)
    if ckpt is None:
        pattern = {
            "rcan": "data/WDC/Train_WDC/Three_Teacher_WDC_RCAN_R5_e5/*_ddpm.pth.tar",
            "swinir": "data/WDC/Train_WDC/Three_Teacher_WDC_SwinIR/*_ddpm.pth.tar",
            "restormer": "data/WDC/Train_WDC/Three_Teacher_WDC_Restormer/*_ddpm.pth.tar",
            "student": "data/WDC/Train_WDC/Three_Student_WDC_Finish/*.pth.tar",
        }[kind]
        files = sorted(glob.glob(str(ROOT / pattern)))
        if not files:
            raise FileNotFoundError(f"no checkpoint for {kind} ({pattern})")
        ckpt = files[-1]

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
    if kind == "student":
        from models.student import Student
        m = Student(cfg)
    else:
        m = build_teacher(cfg, kind)
    m.load_state_dict(sd, strict=True)
    m.to(device).eval()
    return m, cfg, ckpt, ck.get("step")


def evaluate(model, cfg, lr, gt, pan, condition, device, seed=61, skip=()):
    torch.manual_seed(seed)
    psnrs, ssims, sams, ergas, ccs = [], [], [], [], []
    with torch.no_grad():
        for i in range(gt.shape[0]):
            if i in skip:
                continue
            noisy = condition(torch.from_numpy(lr[i:i+1]))
            out = model(noisy.to(device), torch.from_numpy(pan[i:i+1]).to(device))[0].cpu()
            ref = torch.from_numpy(gt[i:i+1])
            psnrs.append(utils.PSNR(out, ref).item())
            ssims.append(calculate_ssim(out, ref).item())
            sams.append(utils.SAM(out, ref).item())
            ergas.append(utils.ERGAS(out, ref, 4).item())
            ccs.append(utils.cross_correlation(out, ref).mean().item())
    return {
        "PSNR": float(np.mean(psnrs)),
        "SSIM": float(np.mean(ssims)),
        "SAM": float(np.mean(sams)),
        "ERGAS": float(np.mean(ergas)),
        "CC": float(np.mean(ccs)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CONFIGS.keys()))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--dataset", default="wdc", choices=list(DATASETS.keys()))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", default=None)
    ap.add_argument("--cfg", default=None, help="explicit config file (overrides dataset default)")
    ap.add_argument("--skip-images", default="", help="comma separated 0-based image indices to exclude")
    ap.add_argument("--cases", default=None, help="comma separated case prefixes, e.g. 1.1,2")
    args = ap.parse_args()

    ds = DATASETS[args.dataset]
    if args.model == "student":
        cfg_path = ds["student_config"]
    elif args.model == "rcan":
        cfg_path = ds["config"]
    else:
        prefix = {"wdc": "WDC", "pavia": "Pavia", "botswana": "Botswana"}[args.dataset]
        cfg_path = f"configs/{prefix}_teacher_{args.model}.yml"
    if args.cfg:
        cfg_path = args.cfg
    model, cfg, ckpt, step = load_model(args.model, args.ckpt, args.device, cfg_path)

    with h5py.File(ROOT / ds["test"], "r") as h:
        keys = set(h.keys())
        gt = standard(h["GT"][...])
        # low-res input: LRHSI (WDC legacy) or MS (standard layout)
        lr = standard(h["LRHSI"][...] if "LRHSI" in keys else h["MS"][...])
        # panchromatic: PAN (standard) or RGB 13-band mean (WDC legacy)
        if "PAN" in keys:
            pan = standard(h["PAN"][...])
        else:
            pan = standard(h["RGB"][...].mean(axis=1, keepdims=True))

    print(f"model={args.model} ckpt={os.path.basename(ckpt)} step={step} dataset={args.dataset}")
    print(f"{'condition':26s} {'PSNR':>8s} {'SSIM':>8s} {'SAM':>8s} {'ERGAS':>8s} {'CC':>8s}")

    rows = []
    for name, fn in build_cases():
        if args.cases and not any(name.startswith(c) for c in args.cases.split(",")):
            continue
        r = evaluate(model, cfg, lr, gt, pan, fn, args.device)
        r["case"] = name
        rows.append(r)
        print(f"{name:26s} {r['PSNR']:8.4f} {r['SSIM']:8.4f} {r['SAM']:8.4f} {r['ERGAS']:8.4f} {r['CC']:8.4f}")

    if args.json:
        Path(args.json).write_text(json.dumps({"model": args.model, "step": step, "rows": rows}, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
