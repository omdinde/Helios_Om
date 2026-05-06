# -*- coding: utf-8 -*-
"""
generate_sample_data.py
========================
Creates synthetic sample data so you can test the app immediately
without the actual LUNA16 / LIDC-IDRI files.

Run once before starting the app:
    python generate_sample_data.py
"""

import os
import numpy as np

# ── Create LIDC-IDRI sample slices (PNG images) ───────────────────────────────
try:
    import cv2

    lidc_dir = os.path.join("data", "lidc", "sample", "images")
    os.makedirs(lidc_dir, exist_ok=True)

    print(f"Generating 60 synthetic LIDC slices -> {lidc_dir}")
    np.random.seed(42)
    for i in range(60):
        # Simulate a lung cross-section: dark background + brighter structures
        img = np.zeros((256, 256), dtype=np.uint8)

        # Outer body ellipse
        cx, cy = 128, 128
        for y in range(256):
            for x in range(256):
                if ((x - cx) / 100) ** 2 + ((y - cy) / 110) ** 2 < 1:
                    img[y, x] = np.random.randint(30, 80)

        # Lung regions (darker ovals)
        cv2.ellipse(img, (90, 128), (35, 55), 0, 0, 360, 20, -1)
        cv2.ellipse(img, (166, 128), (35, 55), 0, 0, 360, 20, -1)

        # Add slice-dependent variation + noise
        variation = int(30 * np.sin(i / 60 * np.pi))
        noise = np.random.normal(0, 8, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise + variation, 0, 255).astype(np.uint8)

        # Randomly add a bright nodule in some slices (adds entropy variety)
        if np.random.rand() > 0.6:
            nx, ny = np.random.randint(70, 186), np.random.randint(80, 176)
            cv2.circle(img, (nx, ny), np.random.randint(3, 10), 200, -1)

        out_path = os.path.join(lidc_dir, f"slice_{i:03d}.png")
        cv2.imwrite(out_path, img)

    print(f"  [OK] {len(os.listdir(lidc_dir))} slice images written.")

except ImportError:
    print("[WARN] OpenCV not installed - skipping LIDC sample generation.")
    print("       Run:  pip install opencv-python")


# ── Create LUNA16 sample .mhd / .raw volume ────────────────────────────────────
try:
    import SimpleITK as sitk

    luna_dir = os.path.join("data", "luna")
    os.makedirs(luna_dir, exist_ok=True)

    print(f"\nGenerating synthetic LUNA16 .mhd volume -> {luna_dir}")

    np.random.seed(0)
    # 80 slices of 256x256, HU-like values
    volume_np = np.random.randint(-1000, 400, (80, 256, 256), dtype=np.int16)

    # Simulate lung structure
    for z in range(80):
        cx, cy = 128, 128
        for y in range(256):
            for x in range(256):
                if ((x - cx) / 110) ** 2 + ((y - cy) / 120) ** 2 < 1:
                    volume_np[z, y, x] = np.random.randint(-900, -600)
                    # Random nodule-like regions
                    if ((x - 90) / 30) ** 2 + ((y - 128) / 45) ** 2 < 1:
                        volume_np[z, y, x] = np.random.randint(-600, -400)

    image = sitk.GetImageFromArray(volume_np)
    image.SetSpacing([0.7, 0.7, 2.5])   # realistic CT voxel spacing

    out_mhd = os.path.join(luna_dir, "sample.mhd")
    sitk.WriteImage(image, out_mhd)
    print(f"  [OK] Volume saved to {out_mhd}  (shape: {volume_np.shape})")

except ImportError:
    print("\n[WARN] SimpleITK not installed - skipping LUNA16 sample generation.")
    print("       Run:  pip install SimpleITK")

print("\n[DONE] Sample data generation complete. Run the app with:")
print("       streamlit run app.py")
