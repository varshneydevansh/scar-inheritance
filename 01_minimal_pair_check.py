#!/usr/bin/env python3
"""Step 1 falsification check: do frozen text/vision embedders collapse minimal pairs?

Tests Devanagari diacritic/gemination pairs and Indian-format numeric pairs against
same-script unrelated controls on frozen multilingual text encoders and CLIP vision.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, features
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

TEXT_MODELS = [
    ("e5-base", "intfloat/multilingual-e5-base", "mean", "query: "),
    ("mpnet-multi", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "mean", ""),
    ("bge-m3", "BAAI/bge-m3", "cls", ""),
]
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

DEVANAGARI_FONT_CANDIDATES = [
    "/System/Library/Fonts/Kohinoor.ttc",
    "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
    "/System/Library/Fonts/Supplemental/DevanagariMT.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def find_font(override: str | None) -> str:
    if override:
        if not os.path.exists(override):
            sys.exit(f"ERROR: --font path not found: {override}")
        return override
    for path in DEVANAGARI_FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    sys.exit("ERROR: No Devanagari font found. Pass --font /path/to/NotoSansDevanagari-Regular.ttf")


def render_crop(text: str, font_path: str, out_dir: Path) -> Image.Image:
    size = 224
    img = Image.new("RGB", (size, size), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font_size = 48
    font = ImageFont.truetype(font_path, font_size)
    bbox = draw.textbbox((0, 0), text, font=font)
    while (bbox[2] - bbox[0]) > 200 and font_size > 16:
        font_size -= 4
        font = ImageFont.truetype(font_path, font_size)
        bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - w) // 2 - bbox[0]
    y = (size - h) // 2 - bbox[1]
    draw.text((x, y), text, fill=(0, 0, 0), font=font)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    img.save(out_dir / f"{digest}.png")
    return img


@torch.no_grad()
def eval_text_model(short_name: str, model_id: str, pooling: str, prefix: str, pairs: dict, device: str) -> dict:
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    def encode(texts: list[str]) -> torch.Tensor:
        enc = tok([prefix + t for t in texts], padding=True, truncation=True, return_tensors="pt").to(device)
        out = model(**enc).last_hidden_state
        if pooling == "cls":
            emb = out[:, 0]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(emb, p=2, dim=-1).cpu()

    rows = []
    for group, pair_list in pairs.items():
        for a, b in pair_list:
            e = encode([a, b])
            sim = float((e[0] @ e[1]).item())
            ta = tok.tokenize(a)
            tb = tok.tokenize(b)
            sa, sb = set(ta), set(tb)
            jacc = len(sa & sb) / max(1, len(sa | sb))
            rows.append({
                "group": group, "a": a, "b": b, "cos_sim": round(sim, 4),
                "tok_a": ta, "tok_b": tb, "tok_jaccard": round(jacc, 4),
            })
    return summarize(short_name, model_id, rows)


@torch.no_grad()
def eval_clip_vision(pairs: dict, font_path: str, crop_dir: Path, device: str) -> dict:
    proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()

    rows = []
    for group, pair_list in pairs.items():
        for a, b in pair_list:
            imgs = [render_crop(a, font_path, crop_dir), render_crop(b, font_path, crop_dir)]
            inputs = proc(images=imgs, return_tensors="pt").to(device)
            feats = F.normalize(model.get_image_features(**inputs), p=2, dim=-1).cpu()
            sim = float((feats[0] @ feats[1]).item())
            rows.append({"group": group, "a": a, "b": b, "cos_sim": round(sim, 4)})
    return summarize("clip-vit-b32", CLIP_MODEL_ID, rows)


def summarize(short_name: str, model_id: str, rows: list[dict]) -> dict:
    def stats(g: str) -> tuple[float, float, float]:
        vals = [r["cos_sim"] for r in rows if r["group"] == g]
        return float(np.mean(vals)), float(np.std(vals)), float(np.max(vals))

    def jacc_mean(g: str) -> float | None:
        vals = [r["tok_jaccard"] for r in rows if r["group"] == g and "tok_jaccard" in r]
        return round(float(np.mean(vals)), 4) if vals else None

    dev_m, dev_s, dev_max = stats("devanagari_minimal")
    dev_cm, dev_cs, _ = stats("devanagari_control")
    num_m, num_s, num_max = stats("indian_numeric_minimal")
    num_cm, num_cs, _ = stats("numeric_control")
    return {
        "name": short_name,
        "model_id": model_id,
        "dev_mean": round(dev_m, 4), "dev_std": round(dev_s, 4), "dev_max": round(dev_max, 4),
        "dev_ctrl": round(dev_cm, 4), "delta_dev": round(dev_m - dev_cm, 4),
        "dev_jacc": jacc_mean("devanagari_minimal"),
        "num_mean": round(num_m, 4), "num_std": round(num_s, 4), "num_max": round(num_max, 4),
        "num_ctrl": round(num_cm, 4), "delta_num": round(num_m - num_cm, 4),
        "num_jacc": jacc_mean("indian_numeric_minimal"),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.json")
    ap.add_argument("--font", default=None)
    ap.add_argument("--out", default="results/01_minimal_pair_check.json")
    ap.add_argument("--skip-bge", action="store_true")
    args = ap.parse_args()

    raqm_ok = bool(features.check("raqm"))
    if not raqm_ok:
        sys.exit("ERROR: Pillow built without libraqm; Devanagari matras will render broken. Install libraqm/harfbuzz.")
    font_path = find_font(args.font)
    device = pick_device()
    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))

    out_path = Path(args.out)
    crop_dir = out_path.parent / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for short_name, model_id, pooling, prefix in TEXT_MODELS:
        if args.skip_bge and short_name == "bge-m3":
            continue
        print(f"[run] {short_name} ({model_id}) on {device} ...")
        results.append(eval_text_model(short_name, model_id, pooling, prefix, pairs, device))

    print(f"[run] clip-vit-b32 ({CLIP_MODEL_ID}) on {device} using {font_path} ...")
    results.append(eval_clip_vision(pairs, font_path, crop_dir, device))

    print("\n=== SUMMARY (Cosine Similarity, Excess Collapse & Mean Tokenizer Jaccard) ===")
    hdr = f"{'model':<14} {'dev_min':>8} {'dev_ctrl':>8} {'delta_d':>8} {'d_jacc':>7} {'num_min':>8} {'num_ctrl':>8} {'delta_n':>8} {'n_jacc':>7}"
    print(hdr)
    print("-" * len(hdr))
    dev_pass, num_pass = 0, 0
    for r in results:
        dj = f"{r['dev_jacc']:.4f}" if r["dev_jacc"] is not None else "   n/a"
        nj = f"{r['num_jacc']:.4f}" if r["num_jacc"] is not None else "   n/a"
        print(
            f"{r['name']:<14} {r['dev_mean']:>8.4f} {r['dev_ctrl']:>8.4f} {r['delta_dev']:>+8.4f} {dj:>7} "
            f"{r['num_mean']:>8.4f} {r['num_ctrl']:>8.4f} {r['delta_num']:>+8.4f} {nj:>7}"
        )
        if r["dev_mean"] >= 0.85 and r["delta_dev"] >= 0.15:
            dev_pass += 1
        if r["num_mean"] >= 0.85 and r["delta_num"] >= 0.15:
            num_pass += 1

    print("\n=== MINIMAL-PAIR DIAGNOSTICS (Tokenizer Overlap vs. Cosine Collapse) ===")
    for r in results:
        if r["dev_jacc"] is None:
            continue
        print(f"[{r['name']}]")
        for row in r["rows"]:
            if row["group"] in ("devanagari_minimal", "indian_numeric_minimal"):
                print(f"  {row['a']} <-> {row['b']} | cos={row['cos_sim']:.4f} | tok_jaccard={row['tok_jaccard']:.4f}")

    print("\n=== STEP 1 GATE READOUT ===")
    print(f"Devanagari collapse confirmed on {dev_pass}/{len(results)} encoders (threshold: mean>=0.85, delta>=0.15)")
    print(f"Numeric collapse confirmed on    {num_pass}/{len(results)} encoders (threshold: mean>=0.85, delta>=0.15)")
    verdict = "PASS" if (dev_pass >= 2 or num_pass >= 2) else "SWAP_MOTIVATING_PAIR"
    print(f"VERDICT: {verdict}")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "raqm_enabled": raqm_ok,
        "font_path": font_path,
        "verdict": verdict,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full output to {out_path} and crops to {crop_dir}/")


if __name__ == "__main__":
    main()
