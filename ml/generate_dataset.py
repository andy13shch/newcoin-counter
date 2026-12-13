"""Generate a realistic YOLO11-seg synthetic dataset from real RGBA coin sprites.

Classes:
  0: coin_wood  (light wooden face, side A)
  1: coin_black (matte black reverse, side B)

Usage:
  python ml/generate_dataset.py --sprites "path/to/sprites" --out "path/to/dataset" --zip "path/to/dataset_yolo_seg.zip"
"""
from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np


def make_background(rng: np.random.Generator, size: int = 640) -> np.ndarray:
    kind = rng.choice(["white", "gray", "wood", "colored", "textured", "dark"], p=[0.28, 0.16, 0.20, 0.18, 0.10, 0.08])

    if kind == "white":
        base = rng.integers(175, 240)
        tint = rng.integers(-8, 9, size=3)
        bg = np.full((size, size, 3), np.clip(base + tint, 0, 255), dtype=np.float32)
    elif kind == "gray":
        base = rng.integers(95, 175)
        tint = rng.integers(-10, 11, size=3)
        bg = np.full((size, size, 3), np.clip(base + tint, 0, 255), dtype=np.float32)
    elif kind == "dark":
        base = rng.integers(45, 95)
        tint = rng.integers(-10, 11, size=3)
        bg = np.full((size, size, 3), np.clip(base + tint, 0, 255), dtype=np.float32)
    elif kind == "wood":
        b = rng.integers(60, 130)
        g = b + rng.integers(20, 50)
        r = g + rng.integers(15, 45)
        bg = np.full((size, size, 3), [b, min(255, g), min(255, r)], dtype=np.float32)
        # Wood grain stripes
        freq = rng.uniform(0.05, 0.22)
        amp = rng.uniform(4.0, 14.0)
        axis = rng.integers(0, 2)
        coords = np.arange(size, dtype=np.float32)
        wave = amp * np.sin(coords * freq + rng.uniform(0, 6.28)) + (amp * 0.4) * np.cos(coords * freq * 2.7)
        if axis == 0:
            bg += wave[:, None, None]
        else:
            bg += wave[None, :, None]
    elif kind == "colored":
        palette = [
            (185, 90, 30),   # blue
            (75, 150, 45),   # green
            (55, 60, 175),   # red
            (165, 145, 45),  # teal
            (120, 70, 150),  # purple
            (95, 175, 195),  # yellow-tan
        ]
        c = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32)
        c += rng.uniform(-25, 25, size=3)
        bg = np.full((size, size, 3), np.clip(c, 20, 240), dtype=np.float32)
    else:
        # Textured fabric / tabletop
        base = rng.integers(90, 210, size=3).astype(np.float32)
        bg = np.full((size, size, 3), base, dtype=np.float32)
        low_noise = rng.normal(0, rng.uniform(8, 22), size=(size // 4, size // 4, 3)).astype(np.float32)
        bg += cv.resize(low_noise, (size, size), interpolation=cv.INTER_LINEAR)

    # Uneven illumination gradient (like a desk lamp on one side)
    angle = rng.uniform(0, 2 * math.pi)
    strength = rng.uniform(8.0, 48.0)
    xs = np.linspace(-0.5, 0.5, size, dtype=np.float32)
    ys = np.linspace(-0.5, 0.5, size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    grad = (xx * math.cos(angle) + yy * math.sin(angle)) * strength
    bg += grad[:, :, None]

    # Subtle sensor noise
    bg += rng.normal(0, rng.uniform(1.0, 3.5), size=bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def rotate_scale_rgba(rgba: np.ndarray, angle_deg: float, scale: float) -> np.ndarray:
    h, w = rgba.shape[:2]
    nh = max(8, int(round(h * scale)))
    nw = max(8, int(round(w * scale)))
    resized = cv.resize(rgba, (nw, nh), interpolation=cv.INTER_AREA if scale < 1.0 else cv.INTER_LINEAR)
    diag = int(math.ceil(math.hypot(nw, nh))) + 4
    canvas = np.zeros((diag, diag, 4), dtype=np.uint8)
    ox, oy = (diag - nw) // 2, (diag - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    M = cv.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle_deg, 1.0)
    return cv.warpAffine(canvas, M, (diag, diag), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def load_sprites(sprites_dir: Path) -> list[tuple[int, np.ndarray]]:
    sprites = []
    for p in sorted(sprites_dir.glob("*.png")):
        img = cv.imread(str(p), cv.IMREAD_UNCHANGED)
        if img is None or img.shape[2] != 4:
            continue
        cls_id = 0 if p.stem.startswith("wood") else 1
        sprites.append((cls_id, img))
    if not sprites:
        raise FileNotFoundError(f"No RGBA sprites found in {sprites_dir}")
    return sprites


def render_sample(
    rng: np.random.Generator,
    sprites: list[tuple[int, np.ndarray]],
    img_size: int = 640,
) -> tuple[np.ndarray, list[str]]:
    canvas = make_background(rng, img_size).astype(np.float32)
    n_coins = int(rng.integers(6, 48))
    global_scale = float(rng.uniform(0.55, 1.25))

    # Shared shadow offset for the whole scene
    sh_dx = int(rng.integers(-5, 6))
    sh_dy = int(rng.integers(-5, 6))
    sh_alpha = float(rng.uniform(0.12, 0.32))

    # Global lighting shift for coins
    coin_gain = float(rng.uniform(0.84, 1.18))
    coin_bias = rng.uniform(-12.0, 12.0, size=3).astype(np.float32)

    placed: list[tuple[float, float, float]] = []  # (cx, cy, r)
    labels: list[str] = []

    for _ in range(n_coins):
        cls_id, sprite = sprites[int(rng.integers(0, len(sprites)))]
        scale = global_scale * float(rng.uniform(0.95, 1.05))
        angle = float(rng.uniform(0.0, 360.0))
        patch = rotate_scale_rgba(sprite, angle, scale)
        ph, pw = patch.shape[:2]

        alpha_mask = (patch[:, :, 3] > 127).astype(np.uint8) * 255
        cnts, _ = cv.findContours(alpha_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv.contourArea)
        area = cv.contourArea(cnt)
        if area < 60:
            continue
        r_est = math.sqrt(area / math.pi)

        # 35% chance to intentionally place tightly touching an existing coin
        pos = None
        if placed and rng.random() < 0.35:
            ref_cx, ref_cy, ref_r = placed[int(rng.integers(0, len(placed)))]
            for _try in range(24):
                theta = float(rng.uniform(0, 2 * math.pi))
                dist = (ref_r + r_est) * float(rng.uniform(0.98, 1.08))
                cx = ref_cx + math.cos(theta) * dist
                cy = ref_cy + math.sin(theta) * dist
                if cx - pw / 2 < 4 or cx + pw / 2 >= img_size - 4 or cy - ph / 2 < 4 or cy + ph / 2 >= img_size - 4:
                    continue
                if all(math.hypot(cx - px, cy - py) >= (r_est + pr) * 0.94 for px, py, pr in placed):
                    pos = (cx, cy)
                    break

        if pos is None:
            margin = int(max(pw, ph) // 2) + 4
            if margin * 2 >= img_size:
                continue
            for _try in range(40):
                cx = float(rng.integers(margin, img_size - margin))
                cy = float(rng.integers(margin, img_size - margin))
                if all(math.hypot(cx - px, cy - py) >= (r_est + pr) * 1.02 for px, py, pr in placed):
                    pos = (cx, cy)
                    break

        if pos is None:
            continue

        cx, cy = pos
        x0 = int(round(cx - pw / 2.0))
        y0 = int(round(cy - ph / 2.0))
        x1, y1 = x0 + pw, y0 + ph
        if x0 < 0 or y0 < 0 or x1 > img_size or y1 > img_size:
            continue

        # Soft drop shadow
        sx0 = max(0, x0 + sh_dx)
        sy0 = max(0, y0 + sh_dy)
        sx1 = min(img_size, x1 + sh_dx)
        sy1 = min(img_size, y1 + sh_dy)
        if sx1 > sx0 and sy1 > sy0:
            px0, py0 = sx0 - (x0 + sh_dx), sy0 - (y0 + sh_dy)
            px1, py1 = px0 + (sx1 - sx0), py0 + (sy1 - sy0)
            sh = cv.GaussianBlur(patch[py0:py1, px0:px1, 3].astype(np.float32) / 255.0, (7, 7), 2.0)
            canvas[sy0:sy1, sx0:sx1] *= (1.0 - sh[:, :, None] * sh_alpha)

        # Alpha-blend coin with slight per-coin exposure variation
        a = patch[:, :, 3:4].astype(np.float32) / 255.0
        bgr = patch[:, :, :3].astype(np.float32) * (coin_gain * float(rng.uniform(0.94, 1.06))) + coin_bias
        bgr = np.clip(bgr, 0, 255)
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - a) + bgr * a

        # YOLO-seg polygon label (simplified to 16-24 vertices)
        eps = max(0.8, 0.012 * cv.arcLength(cnt, True))
        approx = cv.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 4:
            continue
        coords = []
        for vx, vy in approx:
            nx = np.clip((vx + x0) / float(img_size), 0.0, 1.0)
            ny = np.clip((vy + y0) / float(img_size), 0.0, 1.0)
            coords.append(f"{nx:.5f} {ny:.5f}")
        labels.append(f"{cls_id} " + " ".join(coords))
        placed.append((cx, cy, r_est))

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    # Mild camera blur occasionally
    if rng.random() < 0.45:
        out = cv.GaussianBlur(out, (3, 3), float(rng.uniform(0.4, 0.9)))
    return out, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sprites", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zip", type=Path, default=None)
    parser.add_argument("--train", type=int, default=600)
    parser.add_argument("--val", type=int, default=120)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sprites = load_sprites(args.sprites)
    rng = np.random.default_rng(args.seed)

    if args.out.exists():
        shutil.rmtree(args.out)

    for split, count in [("train", args.train), ("val", args.val)]:
        img_dir = args.out / "images" / split
        lbl_dir = args.out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            img, lbls = render_sample(rng, sprites, args.size)
            stem = f"{split}_{idx:04d}"
            cv.imwrite(str(img_dir / f"{stem}.jpg"), img, [int(cv.IMWRITE_JPEG_QUALITY), int(rng.integers(82, 96))])
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lbls), encoding="utf-8")

    yaml_text = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: coin_wood\n"
        "  1: coin_black\n"
    )
    (args.out / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Dataset generated at {args.out}: train={args.train}, val={args.val}")

    if args.zip is not None:
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        archive_base = str(args.zip).removesuffix(".zip")
        zip_path = shutil.make_archive(archive_base, "zip", root_dir=str(args.out))
        size_mb = Path(zip_path).stat().st_size / (1024 * 1024)
        print(f"Archive created: {zip_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
