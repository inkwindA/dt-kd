#!/usr/bin/env python3
"""Variance / repeatability experiment for reviewer #3, point 3.

No re-training: the trained model is frozen and we only re-run inference with
three different random seeds for the noise realisation.  Both per-image scores
and the mean +- std over the three runs are reported.

Usage
-----
    python tools/eval_variance.py --dataset pavia --model student \
        --cfg configs/Pavia_student_192_lr2e5.yml \
        --ckpt data/Pavia/Train_Pavia/Three_Student_pavia_Finish_ch192_lr2e5/HSI31.38868.pth.tar \
        --sigma 0.3 --seeds 0 1 2 --json results/variance_pavia.json
"""
from __future__ import annotations

import argparse
import json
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
from models.student import Student  # noqa: E402
from models.teacher_backbones import build_teacher  # noqa: E402
from teacher_trainer import calculate_ssim  # noqa: E402

DATASETS = {
    "pavia": {"test": "data/Pavia/Test_Pavia.h5"},
    "wdc": {"test": "data/WDC/Test_WDC.h5"},
    "botswana": {"test": "data/Botswana/Test_Botswana.h5"},
}


def d2n(c):
    ns = argparse.Namespace()
    for k, v in c.items():
        setattr(ns, k, d2n(v) if isinstance(v, dict) else v)
    return ns


def standard(X):
    X = np.copy(X).astype(np.float32)
    for i in range(X.shape[0]):
        lo, hi = X[i].min(), X[i].max()
        X[i] = (X[i] - lo) / (hi - lo + 1e-12)
    return X


def load_test(dataset):
    with h5py.File(ROOT / DATASETS[dataset]["test"], "r") as h:
        keys = set(h.keys())
        gt = standard(h["GT"][...])
        lr = standard(h["LRHSI"][...] if "LRHSI" in keys else h["MS"][...])
        if "PAN" in keys:
            pan = standard(h["PAN"][...])
        else:
            pan = standard(h["RGB"][...].mean(axis=1, keepdims=True))
    return torch.from_numpy(gt), torch.from_numpy(lr), torch.from_numpy(pan)


def build_model(kind, cfg_path, ckpt, device):
    cfg = d2n(yaml.safe_load(open(ROOT / cfg_path)))
    cfg.device = torch.device(device)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
    m = Student(cfg) if kind == "student" else build_teacher(cfg, kind)
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval(), cfg


@torch.no_grad()
def run_once(model, gt, lr, pan, sigma, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rows = []
    for i in range(gt.shape[0]):
        x = lr[i:i + 1].to(device)
        p = pan[i:i + 1].to(device)
        # noise drawn on-device with the requested seed
        # NOTE: no clamping - the training pipeline adds noise without clipping,
        # and clipping would destroy the negative half of the perturbation.
        x_noisy = x + torch.randn_like(x) * sigma
        out = model(x_noisy, p)[0].cpu()
        ref = gt[i:i + 1]
        rows.append({
            "image": i,
            "PSNR": utils.PSNR(out, ref).item(),
            "SSIM": calculate_ssim(out, ref).item(),
            "SAM": utils.SAM(out, ref).item(),
            "ERGAS": utils.ERGAS(out, ref, 4).item(),
            "CC": utils.cross_correlation(out, ref).mean().item(),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pavia", choices=list(DATASETS))
    ap.add_argument("--model", default="student", choices=["student", "rcan", "swinir", "restormer"])
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    gt, lr, pan = load_test(args.dataset)
    model, _ = build_model(args.model, args.cfg, args.ckpt, args.device)

    runs = []
    for seed in args.seeds:
        rows = run_once(model, gt, lr, pan, args.sigma, seed, args.device)
        runs.append({"seed": seed, "per_image": rows})
        m = {k: float(np.mean([r[k] for r in rows])) for k in ("PSNR", "SSIM", "SAM", "ERGAS", "CC")}
        print(f"seed={seed}: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))

    # aggregate: mean / std over the 3 seeds, per metric
    metrics = ("PSNR", "SSIM", "SAM", "ERGAS", "CC")
    agg = {}
    for k in metrics:
        per_seed = [np.mean([r[k] for r in run["per_image"]]) for run in runs]
        agg[k] = {"mean": float(np.mean(per_seed)), "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0}

    print("\n=== aggregate over seeds ===")
    for k, v in agg.items():
        print(f"{k}: {v['mean']:.4f} ± {v['std']:.4f}")

    # ---- per-image tables ----
    print("\n=== per-image scores (per seed) ===")
    metrics = ("PSNR", "SSIM", "SAM", "ERGAS", "CC")
    for run in runs:
        print(f"\n[seed={run['seed']}]")
        hdr = "image | " + " | ".join(m for m in metrics)
        print(hdr)
        print("-" * len(hdr))
        for r in run["per_image"]:
            print(f"{r['image']}     | " + " | ".join(f"{r[m]:.4f}" for m in metrics))

    print("\n=== per-image mean over seeds ===")
    n_img = len(runs[0]["per_image"])
    for i in range(n_img):
        vals = {m: [run["per_image"][i][m] for run in runs] for m in metrics}
        print(f"image {i}: " + "  ".join(
            f"{m}={np.mean(vals[m]):.4f}±{np.std(vals[m], ddof=1) if len(vals[m])>1 else 0:.4f}" for m in metrics))

    if args.json:
        Path(args.json).write_text(json.dumps({
            "dataset": args.dataset,
            "model": args.model,
            "ckpt": args.ckpt,
            "sigma": args.sigma,
            "seeds": args.seeds,
            "per_run": runs,
            "aggregate": agg,
        }, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
