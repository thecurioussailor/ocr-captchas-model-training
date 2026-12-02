"""
Generate synthetic text CAPTCHAs with labels.

Usage:
    python generate.py --out data/train --n 200000
    python generate.py --out data/val   --n 10000 --seed 2
    python generate.py --out data/test  --n 5000  --seed 3

Output:
    <out>/images/0000/0000000.png ...   (10k images per subfolder, keeps the filesystem fast)
    <out>/labels.csv                    (columns: path,label)

Once you have Harish's real samples, match the style: --length-min/--length-max,
--charset, --width/--height and the fonts (--fonts path/to/*.ttf).
"""
import argparse
import csv
import glob
import os
import random
import string
from multiprocessing import Pool

from captcha.image import ImageCaptcha

DEFAULT_CHARSET = string.digits + string.ascii_uppercase
PER_FOLDER = 10_000


def make_chunk(job):
    start, end, cfg = job
    rng = random.Random(cfg["seed"] * 1_000_003 + start)
    gen = ImageCaptcha(width=cfg["width"], height=cfg["height"], fonts=cfg["fonts"] or None)
    rows = []
    for i in range(start, end):
        length = rng.randint(cfg["length_min"], cfg["length_max"])
        label = "".join(rng.choice(cfg["charset"]) for _ in range(length))
        rel = os.path.join("images", f"{i // PER_FOLDER:04d}", f"{i:07d}.png")
        path = os.path.join(cfg["out"], rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        gen.write(label, path)
        rows.append((rel.replace(os.sep, "/"), label))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--charset", default=DEFAULT_CHARSET)
    p.add_argument("--length-min", type=int, default=4)
    p.add_argument("--length-max", type=int, default=6)
    p.add_argument("--width", type=int, default=200)
    p.add_argument("--height", type=int, default=70)
    p.add_argument("--fonts", default="", help="glob for .ttf fonts, e.g. fonts/*.ttf")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    cfg = {
        "out": args.out,
        "charset": args.charset,
        "length_min": args.length_min,
        "length_max": args.length_max,
        "width": args.width,
        "height": args.height,
        "fonts": sorted(glob.glob(args.fonts)) if args.fonts else [],
        "seed": args.seed,
    }
    os.makedirs(args.out, exist_ok=True)

    chunk = 2_000
    jobs = [(s, min(s + chunk, args.n), cfg) for s in range(0, args.n, chunk)]
    rows = []
    with Pool(args.workers) as pool:
        for i, part in enumerate(pool.imap(make_chunk, jobs), 1):
            rows.extend(part)
            print(f"\r{len(rows)}/{args.n} images", end="", flush=True)
    print()

    with open(os.path.join(args.out, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)
    print(f"Done. Labels written to {os.path.join(args.out, 'labels.csv')}")


if __name__ == "__main__":
    main()
