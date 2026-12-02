"""
Train the CRNN with CTC loss.

Usage:
    python train.py --train data/train --val data/val --epochs 15 --batch-size 128

Best model (by validation accuracy) is saved to checkpoints/best.pt.
Works on CUDA (Windows GPU), MPS (Mac) or CPU.
"""
import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import CRNN, CaptchaDataset, Charset, collate, pick_device, read_labels, score


def evaluate(model, loader, charset, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, _, _, lab in loader:
            out = model(x.to(device)).float()
            preds += charset.decode_greedy(out)
            labels += lab
    model.train()
    return score(preds, labels), list(zip(preds[:5], labels[:5]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="checkpoints")
    args = p.parse_args()

    device = pick_device()
    print(f"Device: {device}")

    # Charset = every character seen in training labels.
    chars = "".join(sorted({c for _, lab in read_labels(args.train) for c in lab}))
    charset = Charset(chars)
    print(f"Charset ({len(chars)}): {chars}")

    train_ds = CaptchaDataset(args.train, charset)
    val_ds = CaptchaDataset(args.val, charset)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers,
                          collate_fn=collate, pin_memory=pin, drop_last=True,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, args.batch_size * 2, num_workers=args.workers, collate_fn=collate)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    model = CRNN(charset.num_classes).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_dl))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(args.out, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        t0, total = time.time(), 0.0
        for step, (x, y, y_len, _) in enumerate(train_dl, 1):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x)
            log_probs = out.float()
            if device.type == "mps":  # CTC loss isn't implemented on MPS; compute it on CPU
                log_probs = log_probs.cpu()
            else:
                y, y_len = y.to(device), y_len.to(device)
            T, B = log_probs.shape[:2]
            in_len = torch.full((B,), T, dtype=torch.long, device=log_probs.device)
            loss = ctc(log_probs, y, in_len, y_len)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            total += loss.item()
            if step % 50 == 0:
                print(f"\r  epoch {epoch} step {step}/{len(train_dl)} loss {total / step:.4f}",
                      end="", flush=True)

        (acc, cer), samples = evaluate(model, val_dl, charset, device)
        print(f"\rEpoch {epoch}/{args.epochs}  loss {total / len(train_dl):.4f}  "
              f"val_acc {acc:.4f}  val_CER {cer:.4f}  ({time.time() - t0:.0f}s)")
        print("  samples (pred | true):", ", ".join(f"{p}|{t}" for p, t in samples))
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "charset": chars},
                       os.path.join(args.out, "best.pt"))
            print(f"  saved new best ({acc:.4f})")
    print(f"Best val accuracy: {best:.4f}")


if __name__ == "__main__":  # required on Windows when workers > 0
    main()
