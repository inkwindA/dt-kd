#!/usr/bin/env python3
"""Measure Params / FLOPs / inference latency for the complexity table.

Replaces the scatter plot (Fig. 10) with a quantitative table, addressing
reviewer #3, point 4.

Protocol
--------
* Params      : sum of trainable parameters.
* FLOPs       : thop on a single forward pass with the *test-time* input
                (LRHS at LR size + PAN at PAN size). MACs are reported;
                FLOPs = 2 x MACs if the venue expects FLOPs.
* Latency     : CUDA events, 20 warm-up iterations excluded, then the mean and
                median of 100 timed iterations (batch = 1).
* Device      : whatever GPU is present; the device name is printed so the
                paper can state it (the original runs used RTX 4090).

Usage
-----
    python tools/measure_complexity.py --dataset pavia --model student
    python tools/measure_complexity.py --dataset pavia --model teacher
    python tools/measure_complexity.py --dataset wdc   --model all --json results/complexity.json
    python tools/measure_complexity.py --all --json results/complexity.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import models  # noqa: E402
from models.student import Student  # noqa: E402
from models.teacher_backbones import build_teacher  # noqa: E402

DATASET_CFG = {
    "pavia": "configs/Pavia_teacher.yml",
    "wdc": "configs/WDC_teacher.yml",
}
STUDENT_CFG = {
    "pavia": "configs/Pavia_student.yml",
    "wdc": "configs/WDC_student.yml",
}


def d2n(c):
    ns = argparse.Namespace()
    for k, v in c.items():
        setattr(ns, k, d2n(v) if isinstance(v, dict) else v)
    return ns


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def flops_thop(model, inputs):
    from thop import profile
    m = model.eval()
    macs, _ = profile(m, inputs=inputs, verbose=False)
    return macs


@torch.no_grad()
def latency(model, inputs, device, warmup=20, iters=100):
    model.eval()
    for _ in range(warmup):
        model(*inputs)
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        model(*inputs)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    t = torch.tensor(times)
    return float(t.mean()), float(t.median()), float(t.std())


def build(kind, dataset, device):
    if kind == "student":
        cfg = d2n(yaml.safe_load(open(ROOT / STUDENT_CFG[dataset])))
        m = Student(cfg)
    else:
        cfgf = DATASET_CFG[dataset]
        if kind not in ("rcan", "teacher"):
            cfgf = f"configs/{dataset.capitalize()}_teacher_{kind}.yml"
        cfg = d2n(yaml.safe_load(open(ROOT / cfgf)))
        m = build_teacher(cfg, "rcan" if kind == "teacher" else kind)
    return m.to(device), cfg


def measure(kind, dataset, device):
    m, cfg = build(kind, dataset, device)
    C = cfg.data.spectral_bands
    LR = cfg.data.LR_size
    PAN = cfg.data.PAN_size
    lrhs = torch.zeros(1, C, LR, LR, device=device)
    pan = torch.zeros(1, 1, PAN, PAN, device=device)
    macs = flops_thop(m, (lrhs, pan))
    mean, med, std = latency(m, (lrhs, pan), device)
    return {
        "dataset": dataset,
        "model": kind,
        "params_M": count_params(m) / 1e6,
        "macs_G": macs / 1e9,
        "flops_G": 2 * macs / 1e9,
        "latency_ms_mean": mean,
        "latency_ms_median": med,
        "latency_ms_std": std,
        "input": f"LRHS({C},{LR},{LR}) + PAN(1,{PAN},{PAN})",
        "device": torch.cuda.get_device_name(0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pavia", choices=list(DATASET_CFG))
    ap.add_argument("--model", default="all",
                    choices=["all", "student", "teacher", "rcan", "swinir", "restormer"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    kinds = ["student", "teacher", "swinir", "restormer"] if args.model == "all" else [args.model]
    rows = []
    for k in kinds:
        try:
            r = measure(k, args.dataset, args.device)
            rows.append(r)
            print(f"{r['dataset']:6s} {r['model']:10s} params={r['params_M']:8.2f}M  "
                  f"MACs={r['macs_G']:8.2f}G  FLOPs={r['flops_G']:8.2f}G  "
                  f"latency={r['latency_ms_mean']:7.2f}±{r['latency_ms_std']:.2f} ms  "
                  f"({r['device']})")
        except Exception as e:  # noqa: BLE001
            print(f"{k}: failed - {e}")

    if args.json and rows:
        Path(args.json).write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
