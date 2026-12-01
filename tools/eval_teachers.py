#!/usr/bin/env python3
"""Full-metric evaluation of a teacher backbone on the WDC test set.

Used for the reviewer #2 (point 3) backbone ablation: RCAN vs SwinIR vs
Restormer teachers are evaluated with exactly the same protocol so the
PSNR / SSIM / SAM / ERGAS / CC numbers are directly comparable.

Usage:
    python tools/eval_teachers.py --teacher rcan
    python tools/eval_teachers.py --teacher swinir --sigma 0.3
    python tools/eval_teachers.py --teacher restormer --ckpt <path>
    python tools/eval_teachers.py --all          # all three, same protocol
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
from models.teacher_backbones import build_teacher  # noqa: E402
from teacher_trainer import calculate_ssim  # noqa: E402

CONFIGS = {
    "rcan": "configs/WDC_teacher.yml",
    "swinir": "configs/WDC_teacher_swinir.yml",
    "restormer": "configs/WDC_teacher_restormer.yml",
}
CKPT_DIRS = {
    "rcan": "data/WDC/Train_WDC/Three_Teacher_WDC_RCAN_R5_e5",
    "swinir": "data/WDC/Train_WDC/Three_Teacher_WDC_SwinIR",
    "restormer": "data/WDC/Train_WDC/Three_Teacher_WDC_Restormer",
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


def load_ckpt(kind: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    files = sorted(glob.glob(os.path.join(ROOT / CKPT_DIRS[kind], "*_ddpm.pth.tar")))
    if not files:
        raise FileNotFoundError(f"no checkpoint under {CKPT_DIRS[kind]}")
    return files[-1]


def evaluate(kind: str, sigma: float, device: str, ckpt: str | None, seed: int = 61):
    cfg_path = ROOT / CONFIGS[kind]
    cfg = d2n(yaml.safe_load(open(cfg_path)))
    cfg.device = torch.device(device)

    ckpt_path = load_ckpt(kind, ckpt)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
    m = build_teacher(cfg, kind)
    m.load_state_dict(sd, strict=True)
    m.to(device).eval()

    with h5py.File(ROOT / "data/WDC/Test_WDC.h5", "r") as h:
        gt = standard(h["GT"][...])
        lr = standard(h["LRHSI"][...])
        rgb = h["RGB"][...]
    pan = standard(rgb.mean(axis=1, keepdims=True))

    gt_t = torch.from_numpy(gt)
    pan_t = torch.from_numpy(pan)
    lr_t = torch.from_numpy(lr)

    torch.manual_seed(seed)
    inp = lr_t + (torch.randn_like(lr_t) * sigma if sigma > 0 else 0)

    psnrs, ssims, sams, ergas, ccs = [], [], [], [], []
    outs = []
    with torch.no_grad():
        for i in range(gt_t.shape[0]):
            o = m(inp[i:i+1].to(device), pan_t[i:i+1].to(device))[0].cpu()
            outs.append(o)
            ref = gt_t[i:i+1]
            psnrs.append(utils.PSNR(o, ref).item())
            ssims.append(calculate_ssim(o, ref).item())
            sams.append(utils.SAM(o, ref).item())
            ergas.append(utils.ERGAS(o, ref, 4).item())
            ccs.append(utils.cross_correlation(o, ref).mean().item())

    n_params = sum(p.numel() for p in m.parameters())
    res = {
        "teacher": kind,
        "checkpoint": os.path.basename(ckpt_path),
        "step": ck.get("step"),
        "sigma": sigma,
        "PSNR": float(np.mean(psnrs)),
        "SSIM": float(np.mean(ssims)),
        "SAM": float(np.mean(sams)),
        "ERGAS": float(np.mean(ergas)),
        "CC": float(np.mean(ccs)),
        "params_M": n_params / 1e6,
        "per_image_PSNR": [round(float(p), 4) for p in psnrs],
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=list(CONFIGS.keys()))
    ap.add_argument("--all", action="store_true", help="evaluate all three backbones")
    ap.add_argument("--sigma", type=float, default=0.3, help="test Gaussian noise std (default 0.3, as in the paper)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--json", default=None, help="write results to this JSON file")
    args = ap.parse_args()

    kinds = list(CONFIGS.keys()) if args.all else [args.teacher]
    if not kinds or kinds == [None]:
        ap.error("pass --teacher or --all")

    results = []
    for k in kinds:
        try:
            r = evaluate(k, args.sigma, args.device, args.ckpt if len(kinds) == 1 else None)
            results.append(r)
            print(f"[{k:9s}] ckpt={r['checkpoint']} step={r['step']} "
                  f"PSNR={r['PSNR']:.4f} SSIM={r['SSIM']:.4f} SAM={r['SAM']:.4f} "
                  f"ERGAS={r['ERGAS']:.4f} CC={r['CC']:.4f} params={r['params_M']:.2f}M")
        except Exception as e:  # noqa: BLE001
            print(f"[{k:9s}] failed: {e}")

    if results:
        print("\n=== comparison (sigma=%.2f) ===" % args.sigma)
        print(f"{'teacher':10s} {'PSNR':>8s} {'SSIM':>8s} {'SAM':>8s} {'ERGAS':>8s} {'CC':>8s} {'params':>9s}")
        for r in results:
            print(f"{r['teacher']:10s} {r['PSNR']:8.4f} {r['SSIM']:8.4f} {r['SAM']:8.4f} "
                  f"{r['ERGAS']:8.4f} {r['CC']:8.4f} {r['params_M']:8.2f}M")
        if args.json:
            Path(args.json).write_text(json.dumps(results, indent=2))
            print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
