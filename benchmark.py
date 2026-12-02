"""
Benchmark your CRNN against off-the-shelf OCR on the same test set.

Usage:
    python benchmark.py --test data/test --engines tesseract,easyocr --limit 500
    python benchmark.py --test data/test --checkpoint checkpoints/best.pt \
        --engines crnn,tesseract,easyocr,paddleocr,trocr

Metrics per engine: full-CAPTCHA accuracy, character error rate (CER), ms per image.
Results are printed and saved to results.csv. Engines that aren't installed are skipped.
"""
import argparse
import csv
import re
import time

import numpy as np
from PIL import Image

from common import load_crnn, pick_device, preprocess, read_labels, score


def clean(text, case_insensitive):
    text = re.sub(r"[^0-9A-Za-z]", "", text or "")
    return text.upper() if case_insensitive else text


# ---------- engines: each returns predict(list_of_PIL) -> list_of_str ----------
def engine_crnn(args, charset_hint):
    import torch
    device = pick_device()
    model, charset = load_crnn(args.checkpoint, device)

    def predict(imgs):
        with torch.no_grad():
            x = torch.stack([preprocess(im) for im in imgs]).to(device)
            return charset.decode_greedy(model(x).float())
    return predict


def engine_tesseract(args, charset_hint):
    import pytesseract
    cfg = f"--psm 7 -c tessedit_char_whitelist={charset_hint}"
    def run(im):
        try:
            return pytesseract.image_to_string(im, config=cfg, timeout=5)
        except Exception:
            return ""  # Tesseract crashes on some distorted images; count as wrong
    return lambda imgs: [run(im) for im in imgs]


def engine_easyocr(args, charset_hint):
    import easyocr
    reader = easyocr.Reader(["en"], gpu=pick_device().type == "cuda", verbose=False)
    return lambda imgs: ["".join(reader.readtext(np.array(im.convert("RGB")), detail=0,
                                                 allowlist=charset_hint)) for im in imgs]


def engine_paddleocr(args, charset_hint):
    from paddleocr import PaddleOCR
    try:  # PaddleOCR 3.x
        ocr = PaddleOCR(lang="en", use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=False)

        def run(im):
            res = ocr.predict(np.array(im.convert("RGB")))
            return "".join(t for r in res for t in r["rec_texts"])
    except TypeError:  # PaddleOCR 2.x
        ocr = PaddleOCR(lang="en", show_log=False)

        def run(im):
            res = ocr.ocr(np.array(im.convert("RGB")))
            return "".join(line[1][0] for page in (res or []) for line in (page or []))
    return lambda imgs: [run(im) for im in imgs]


def engine_trocr(args, charset_hint):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    name = "microsoft/trocr-small-printed"
    device = pick_device()
    proc = TrOCRProcessor.from_pretrained(name)
    model = VisionEncoderDecoderModel.from_pretrained(name).to(device).eval()

    def predict(imgs):
        px = proc(images=[im.convert("RGB") for im in imgs], return_tensors="pt").pixel_values
        with torch.no_grad():
            ids = model.generate(px.to(device), max_new_tokens=16)
        return proc.batch_decode(ids, skip_special_tokens=True)
    return predict


ENGINES = {"crnn": engine_crnn, "tesseract": engine_tesseract, "easyocr": engine_easyocr,
           "paddleocr": engine_paddleocr, "trocr": engine_trocr}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", required=True)
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--engines", default="crnn,tesseract")
    p.add_argument("--limit", type=int, default=1000, help="number of test images (0 = all)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--case-sensitive", action="store_true")
    p.add_argument("--out", default="results.csv")
    args = p.parse_args()

    items = read_labels(args.test)
    if args.limit:
        items = items[: args.limit]
    ci = not args.case_sensitive
    labels = [clean(lab, ci) for _, lab in items]
    charset_hint = "".join(sorted(set("".join(labels))))
    print(f"Test images: {len(items)}   charset: {charset_hint}\n")

    results = []
    for name in [e.strip() for e in args.engines.split(",") if e.strip()]:
        try:
            predict = ENGINES[name](args, charset_hint)
        except Exception as e:  # not installed / no checkpoint
            print(f"[skip] {name}: {type(e).__name__}: {e}")
            continue
        predict([Image.open(items[0][0]).copy()])  # warm-up, not timed
        preds, t0 = [], time.perf_counter()
        for i in range(0, len(items), args.batch_size):
            imgs = [Image.open(path).copy() for path, _ in items[i:i + args.batch_size]]
            preds += [clean(t, ci) for t in predict(imgs)]
            print(f"\r  {name}: {len(preds)}/{len(items)}", end="", flush=True)
        ms = (time.perf_counter() - t0) * 1000 / len(items)
        acc, cer = score(preds, labels)
        print(f"\r  {name:<10} acc {acc:.4f}   CER {cer:.4f}   {ms:.1f} ms/img")
        results.append({"engine": name, "accuracy": round(acc, 4), "cer": round(cer, 4),
                        "ms_per_image": round(ms, 2)})

    if results:
        print("\n| Engine | Accuracy | CER | ms/img |\n|---|---|---|---|")
        for r in sorted(results, key=lambda r: -r["accuracy"]):
            print(f"| {r['engine']} | {r['accuracy']:.2%} | {r['cer']:.4f} | {r['ms_per_image']} |")
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
