#!/usr/bin/env python3
"""
Generate a tiny synthetic HDF5 dataset matching the layout that
``datasets/HSI.py`` expects, so the pipeline can be exercised end-to-end
without the real (multi-GB) WDC / Pavia / Botswana data.

Layout per sample, as read by ``datasets/HSI.py``. ``LR`` below is the size
declared by ``data.LR_size`` (the low-resolution input), ``PAN`` by
``data.PAN_size``:

    GT   (N, C, PAN, PAN)   L1 reference, C = spectral bands
    LMS  (N, C, LR, LR)     low-resolution HS, upsampled 4x inside the model
    MS   (N, C, LR, LR)     low-resolution multispectral input
    PAN  (N, 1, PAN, PAN)   panchromatic input, at the network's output size

The spatial ratios are fixed by the network (verified empirically against the
current model code):

    PAN = 4 * LR
    - Encoder_LHRS starts with UNF, which upsamples LMS by exactly 4x, so the
      LRHS features have the same spatial size as the PAN features.
    - Encoder_PAN and the Decoder contain no resampling at all, so the network
      output has exactly the PAN spatial size, which is why ``GT`` must be
      stored at PAN resolution for the L1 loss to line up.

Note: datasets/HSI.py reads *all* samples into RAM and indexes them directly
(there is no sliding-window cropping in this revision), so the generated
arrays must already have the required resolution.

Usage:
    python tools/make_synthetic_data.py [--out ./data/smoke]
                                        [--train-name Train_smoke]
                                        [--test-name Test_smoke]
                                        [--bands 191] [--lr 8]
                                        [--n-train 2] [--n-test 1]
"""
import argparse
import os

import h5py
import numpy as np


def make_split(path, n, bands, lr, pan, seed):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        f.create_dataset("GT", data=rng.random((n, bands, pan, pan), dtype=np.float32))
        f.create_dataset("LMS", data=rng.random((n, bands, lr, lr), dtype=np.float32))
        f.create_dataset("MS", data=rng.random((n, bands, lr, lr), dtype=np.float32))
        f.create_dataset("PAN", data=rng.random((n, 1, pan, pan), dtype=np.float32))
    print(f"wrote {path}")
    print(f"    GT =({n},{bands},{pan},{pan})")
    print(f"    LMS=({n},{bands},{lr},{lr})")
    print(f"    MS =({n},{bands},{lr},{lr})")
    print(f"    PAN=({n},1,{pan},{pan})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="./data/smoke", help="output directory")
    p.add_argument("--train-name", default="Train_smoke")
    p.add_argument("--test-name", default="Test_smoke")
    p.add_argument("--bands", type=int, default=191, help="spectral bands (must match configs/*.yml)")
    p.add_argument("--lr", type=int, default=8, help="LR (LMS/MS) spatial size; PAN = 4*LR")
    p.add_argument("--n-train", type=int, default=2)
    p.add_argument("--n-test", type=int, default=1)
    p.add_argument("--seed", type=int, default=61)
    args = p.parse_args()

    pan = args.lr * 4
    os.makedirs(args.out, exist_ok=True)
    make_split(os.path.join(args.out, args.train_name + ".h5"),
               args.n_train, args.bands, args.lr, pan, args.seed)
    make_split(os.path.join(args.out, args.test_name + ".h5"),
               args.n_test, args.bands, args.lr, pan, args.seed + 1)


if __name__ == "__main__":
    main()
