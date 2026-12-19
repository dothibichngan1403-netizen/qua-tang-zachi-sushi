import importlib
import json
import subprocess
import sys
from pathlib import Path


def ensure_packages():
    required = {
        "PIL": "pillow",
        "cv2": "opencv-python-headless",
        "numpy": "numpy",
    }
    for mod, pkg in required.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])


ensure_packages()

import cv2
import numpy as np
from PIL import Image, ImageFilter

IMG_DIR = Path(__file__).resolve().parent / "assets" / "images"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def enhance_image(img_path: Path) -> dict:
    pil_img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = pil_img.size
    rgb = np.array(pil_img)

    # 1. Gentle denoising to clean compression artifacts & low-light grain
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    denoised_bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)

    # 2. Gentle CLAHE on LAB L-channel to clear haze & improve local contrast naturally
    lab = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    # Blend 55% CLAHE + 45% original L for natural warmth
    l_merged = cv2.addWeighted(l_clahe, 0.55, l_ch, 0.45, 0)
    lab_enhanced = cv2.merge((l_merged, a_ch, b_ch))
    bgr_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # Very subtle warmth/vibrance boost (1.06 saturation) without oversaturating
    hsv = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.06, 0, 255)
    bgr_enhanced = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    rgb_enhanced = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(rgb_enhanced)

    # 3. Upscale 2x with Lanczos + gentle edge smoothing if width < 1000px
    upscaled = False
    if orig_w < 1000:
        upscaled = True
        new_size = (orig_w * 2, orig_h * 2)
        out_pil = out_pil.resize(new_size, Image.Resampling.LANCZOS)
        # Gentle bilateral pass to smooth jagged upscaled edges while keeping borders crisp
        up_bgr = cv2.cvtColor(np.array(out_pil), cv2.COLOR_RGB2BGR)
        up_smooth = cv2.bilateralFilter(up_bgr, d=5, sigmaColor=18, sigmaSpace=18)
        out_pil = Image.fromarray(cv2.cvtColor(up_smooth, cv2.COLOR_BGR2RGB))

    # 4. Moderate Unsharp Mask for natural crispness
    out_pil = out_pil.filter(ImageFilter.UnsharpMask(radius=1.3, percent=110, threshold=3))

    final_w, final_h = out_pil.size
    out_pil.save(img_path, format="JPEG", quality=92, optimize=True, subsampling=0)

    return {
        "file": img_path.name,
        "orig_size": [orig_w, orig_h],
        "final_size": [final_w, final_h],
        "upscaled_2x": upscaled,
        "low_res_orig": orig_w < 1000,
    }


def main():
    if not IMG_DIR.exists():
        raise FileNotFoundError(f"Missing directory: {IMG_DIR}")

    results = []
    for p in sorted(IMG_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in EXTS:
            info = enhance_image(p)
            results.append(info)
            print(
                f"Enhanced {info['file']}: {info['orig_size'][0]}x{info['orig_size'][1]} -> "
                f"{info['final_size'][0]}x{info['final_size'][1]} (upscaled={info['upscaled_2x']})"
            )

    manifest_path = IMG_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Processed {len(results)} images. Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
