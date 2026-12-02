# CAPTCHA OCR: train a CRNN and benchmark it against OCR engines

Pipeline: **generate labelled CAPTCHAs → baseline OCR → train CRNN (CNN + BiLSTM + CTC) → benchmark everything on the same test set.**

```
generate.py    synthetic CAPTCHA generator (multiprocess, writes labels.csv)
common.py      preprocessing, dataset, charset, CRNN model, metrics
train.py       CTC training with mixed precision, saves checkpoints/best.pt
benchmark.py   accuracy / CER / speed for crnn, tesseract, easyocr, paddleocr, trocr
```

---

## Step 1 — Set up (Mac first, then Windows)

```bash
python -m venv .venv
# Mac:      source .venv/bin/activate
# Windows:  .venv\Scripts\activate
```

**Install PyTorch** with the exact command from https://pytorch.org:
- Mac: the default `pip install torch torchvision` (MPS support is included)
- Windows: pick your CUDA version (e.g. CUDA 12.x). Update your NVIDIA driver first.

Check it:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.backends.mps.is_available())"
```
On Windows the first value must be `True`. If it's `False`, you installed the CPU build, so reinstall.

**Install the rest:**
```bash
pip install -r requirements.txt
```

**Install the Tesseract program** (pytesseract is only a wrapper):
- Mac: `brew install tesseract`
- Windows: the UB-Mannheim installer (search "tesseract windows installer"), then add
  `C:\Program Files\Tesseract-OCR` to PATH. Check with `tesseract --version`.

---

## Step 2 — Generate a small dataset (Mac)

```bash
python generate.py --out data/train --n 20000
python generate.py --out data/val   --n 2000 --seed 2
python generate.py --out data/test  --n 2000 --seed 3
```
Open a few images in `data/train/images/0000/` and compare them with `labels.csv`.

**When you get Harish's samples:** change the generator to match them (length, character
set, size, fonts). The closer the synthetic data looks to the real CAPTCHAs, the better
the model works on them. Keep the real labelled samples as your **final test set**.

---

## Step 3 — Baseline: how do off-the-shelf OCR tools do? (Mac)

```bash
python benchmark.py --test data/test --engines tesseract,easyocr --limit 500
```
Expect very low accuracy on distorted CAPTCHAs (in a test run, Tesseract got 0.5%).
That's the number your model has to beat.

---

## Step 4 — Make sure training works (Mac, small run)

```bash
python train.py --train data/train --val data/val --epochs 3 --batch-size 64 --workers 2
```
You only need to see the loss going down and no crashes. Don't do long runs on the Air.

---

## Step 5 — Full training (Windows GPU)

Copy the project folder (without `data/`) to Windows and generate the big set there:
```bash
python generate.py --out data/train --n 300000
python generate.py --out data/val   --n 10000 --seed 2
python generate.py --out data/test  --n 5000  --seed 3

python train.py --train data/train --val data/val --epochs 15 --batch-size 128 --workers 4
```
- Watch `nvidia-smi` in another terminal to check GPU usage.
- Out of memory → use `--batch-size 64`.
- GPU usage low or training slow → data loading is the bottleneck: try `--workers 6`.
- Hangs on Windows → try `--workers 0` to check whether DataLoader workers are the cause.
- What to expect: on synthetic CAPTCHAs like these, a CRNN usually reaches 90%+ full-CAPTCHA accuracy.

Best model → `checkpoints/best.pt`.

---

## Step 6 — Benchmark everything

```bash
python benchmark.py --test data/test --engines crnn,tesseract,easyocr --limit 2000
```
This prints a markdown table (paste it into the report or README) and saves `results.csv`.

Optional baselines:
```bash
pip install paddlepaddle paddleocr          # then add ,paddleocr
pip install transformers sentencepiece      # then add ,trocr  (zero-shot TrOCR)
```

---

## Step 7 — Improve (after the baseline works)

1. **Match the real data**: fonts, noise, colours, line strikes. This matters most.
2. **Augmentation**: random rotation, blur, noise, elastic distortion (e.g. `albumentations`).
3. **Mix in real labelled samples** to fine-tune the CRNN after training on synthetic data.
4. **Fine-tune TrOCR** (`trocr-small`) as a stronger comparison. Do this on Kaggle if 6 GB isn't enough.
5. **Error analysis**: look at the wrong predictions. Usually it's confusable pairs like O/0, I/1 and S/5.

## Deliverable checklist
- [ ] Results table: each engine's accuracy, CER and ms/img on the same test set
- [ ] Sample predictions, right and wrong
- [ ] Findings on how breakable the CAPTCHA is and what would make it stronger
