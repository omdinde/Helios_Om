"""
generate_demo_data.py
─────────────────────
Generates synthetic CT-like grayscale PNG slices for both LUNA16 and LIDC-IDRI
dataset structures, so the Sparse Slice Selection app can be tested immediately
without requiring the real datasets.

Usage
-----
    python generate_demo_data.py

Output
------
    data/
      luna/
        scan_001/images/*.png   (80 slices)
        scan_002/images/*.png   (60 slices)
      lidc/
        patient_001/nodule_01/images/*.png  (70 slices)
        patient_002/nodule_01/images/*.png  (50 slices)
"""

import os
import numpy as np
import cv2

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── Configuration ────────────────────────────────────────────────────────────
SLICE_SIZE   = (256, 256)    # px
LUNA_SCANS   = {             # scan_name: n_slices
    "scan_001": 80,
    "scan_002": 60,
}
LIDC_SCANS   = {             # (patient, nodule): n_slices
    ("patient_001", "nodule_01"): 70,
    ("patient_002", "nodule_01"): 50,
}


# ── Synthetic CT Slice Generator ─────────────────────────────────────────────

def _make_ct_slice(h: int, w: int, slice_idx: int, total: int) -> np.ndarray:
    """
    Produce a synthetic grayscale image that loosely resembles a CT axial
    cross-section: soft-tissue ellipse, lung-field voids, noise, and a
    small bright nodule that appears in a subset of the slices.

    Returns uint8 ndarray of shape (h, w).
    """
    canvas = np.zeros((h, w), dtype=np.float32)

    cx, cy = w // 2, h // 2

    # --- Body outline (soft tissue) ---
    body = np.zeros_like(canvas)
    cv2.ellipse(body, (cx, cy), (cx - 10, cy - 15), 0, 0, 360, 1.0, -1)
    canvas += body * np.random.uniform(140, 180)

    # --- Lung fields (dark ellipses) ---
    for dx in (-55, 55):
        lung = np.zeros_like(canvas)
        cv2.ellipse(lung, (cx + dx, cy + 10), (40, 55), 0, 0, 360, 1.0, -1)
        canvas -= lung * np.random.uniform(100, 130)

    # --- Spine (bright circle, posterior) ---
    spine = np.zeros_like(canvas)
    cv2.circle(spine, (cx, cy + 70), 15, 1.0, -1)
    canvas += spine * np.random.uniform(200, 240)

    # --- Gradual anatomy variation along Z ---
    ratio = slice_idx / max(total - 1, 1)
    z_mod  = np.sin(ratio * np.pi) * 30
    canvas += z_mod

    # --- Simulate a small nodule appearing in middle third ---
    lo, hi = int(0.35 * total), int(0.65 * total)
    if lo <= slice_idx <= hi:
        nod_x = cx + np.random.randint(-20, 20)
        nod_y = cy - np.random.randint(10, 40)
        nod   = np.zeros_like(canvas)
        cv2.circle(nod, (nod_x, nod_y), np.random.randint(4, 10), 1.0, -1)
        canvas += nod * np.random.uniform(180, 240)

    # --- Gaussian noise ---
    noise = np.random.normal(0, 8, canvas.shape).astype(np.float32)
    canvas += noise

    # --- Clip & convert ---
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    return canvas


def generate_slices(output_dir: str, n_slices: int) -> None:
    """Write n_slices synthetic CT PNG images to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    h, w = SLICE_SIZE
    for i in range(n_slices):
        img = _make_ct_slice(h, w, i, n_slices)
        filename = os.path.join(output_dir, f"slice_{i:04d}.png")
        cv2.imwrite(filename, img)
    print(f"  Written {n_slices} slices -> {output_dir}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Generating synthetic demo data...\n")

    # LUNA16
    for scan_name, n in LUNA_SCANS.items():
        out = os.path.join("data", "luna", scan_name, "images")
        generate_slices(out, n)

    # LIDC-IDRI
    for (patient, nodule), n in LIDC_SCANS.items():
        out = os.path.join("data", "lidc", patient, nodule, "images")
        generate_slices(out, n)

    print("\nDone. Directory structure created:")
    for root, dirs, files in os.walk("data"):
        depth = root.replace("data", "").count(os.sep)
        indent = "  " * depth
        print(f"{indent}{os.path.basename(root)}/")
        if files:
            sub = "  " * (depth + 1)
            png_count = sum(1 for f in files if f.endswith(".png"))
            print(f"{sub}({png_count} PNG slices)")


if __name__ == "__main__":
    main()
