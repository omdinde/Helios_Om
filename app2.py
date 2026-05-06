"""
Sparse Slice Selection for CT Scans
=====================================
Interactive Streamlit application for selecting informative slices from CT
scan datasets.

  - LUNA16  : reads .raw binary slices from a user-supplied folder path
  - LIDC-IDRI: reads .png image slices from a user-supplied folder path

Methods
-------
  • Uniform Sampling     – evenly spaced slices
  • Entropy-Based        – top-k slices by Shannon entropy of pixel intensities

Usage
-----
    streamlit run app.py
"""

import os
import glob
import struct
import numpy as np
import cv2
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sparse Slice Selection · CT Scans",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# LIGHT THEME — SOFT PROFESSIONAL PALETTE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: #f7f8fc;
    color: #1e293b;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}
section[data-testid="stSidebar"] * {
    color: #374151;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] .stTextInput label,
section[data-testid="stSidebar"] .stNumberInput label {
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: #94a3b8 !important;
}

/* ── Header ── */
.page-header {
    background: linear-gradient(135deg, #eef2ff 0%, #f0fdf4 100%);
    border: 1px solid #e0e7ff;
    border-radius: 14px;
    padding: 2rem 2.2rem 1.6rem;
    margin-bottom: 1.8rem;
}
.page-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #1e1b4b;
    letter-spacing: -0.4px;
    margin-bottom: 0.35rem;
}
.page-subtitle {
    font-size: 0.92rem;
    color: #64748b;
    line-height: 1.5;
}
.badge {
    display: inline-block;
    background: #e0e7ff;
    color: #4338ca;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.2rem 0.65rem;
    border-radius: 20px;
    margin-right: 0.4rem;
    margin-bottom: 0.6rem;
}

/* ── Section heading ── */
.section-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94a3b8;
    padding-bottom: 0.45rem;
    border-bottom: 2px solid #e2e8f0;
    margin-bottom: 1.1rem;
}

/* ── Metric cards ── */
.metric-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1.6rem;
}
.metric-card {
    flex: 1;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.metric-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #4f46e5;
    line-height: 1;
}
.metric-sub {
    font-size: 0.74rem;
    color: #94a3b8;
    margin-top: 0.25rem;
}

/* ── Info / warning / tip boxes ── */
.info-box {
    background: #eff6ff;
    border-left: 3px solid #3b82f6;
    border-radius: 8px;
    padding: 0.85rem 1.1rem;
    font-size: 0.87rem;
    color: #1e40af;
    margin-bottom: 1rem;
    line-height: 1.5;
}
.warn-box {
    background: #fffbeb;
    border-left: 3px solid #f59e0b;
    border-radius: 8px;
    padding: 0.85rem 1.1rem;
    font-size: 0.87rem;
    color: #92400e;
    margin-bottom: 1rem;
    line-height: 1.5;
}
.success-box {
    background: #f0fdf4;
    border-left: 3px solid #22c55e;
    border-radius: 8px;
    padding: 0.85rem 1.1rem;
    font-size: 0.87rem;
    color: #166534;
    margin-bottom: 1rem;
    line-height: 1.5;
}
.structure-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 1rem 1.3rem;
    font-family: 'Courier New', monospace;
    font-size: 0.8rem;
    color: #475569;
    line-height: 1.8;
    margin-top: 0.5rem;
}

/* ── Method chip ── */
.method-chip {
    display: inline-block;
    background: #f0f9ff;
    color: #0369a1;
    border: 1px solid #bae6fd;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    padding: 0.25rem 0.7rem;
    border-radius: 20px;
    margin-bottom: 0.5rem;
}

/* ── Plot card ── */
.plot-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}

hr { border-color: #e2e8f0; border-width: 1px; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_lidc_slices(folder: str) -> Tuple[List[np.ndarray], List[str]]:
    """
    Load PNG (or JPG/BMP) slices from a flat folder for LIDC-IDRI.
    Files are sorted by filename for correct slice order.

    Parameters
    ----------
    folder : absolute or relative path containing .png image files

    Returns
    -------
    images : list of uint8 grayscale arrays
    paths  : corresponding sorted file paths
    """
    if not os.path.isdir(folder):
        raise ValueError(f"Folder not found: '{folder}'")

    extensions = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff", "*.tif")
    paths: List[str] = []
    for ext in extensions:
        paths.extend(glob.glob(os.path.join(folder, ext)))
        paths.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))

    paths = sorted(set(paths), key=lambda p: os.path.basename(p))

    if not paths:
        raise ValueError(
            f"No PNG/image files found in '{folder}'.\n"
            "Ensure the path points directly to the folder containing the slices."
        )

    images: List[np.ndarray] = []
    bad: List[str] = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            images.append(img)
        else:
            bad.append(p)

    if not images:
        raise ValueError(f"Could not decode any images in '{folder}'.")

    return images, paths


def load_luna_raw_slices(
    folder: str,
    width: int,
    height: int,
    dtype: str = "int16",
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Load .raw binary CT slices from a folder for the LUNA16 dataset.

    Each .raw file is treated as a single 2-D slice of shape (height, width)
    stored in the chosen dtype (typically int16 for CT Hounsfield values).

    Parameters
    ----------
    folder : path containing .raw files
    width  : number of columns per slice (e.g. 512)
    height : number of rows    per slice (e.g. 512)
    dtype  : numpy dtype string – 'int16' (default) or 'uint16'

    Returns
    -------
    images : list of uint8 arrays normalised to [0, 255]
    paths  : sorted file paths
    """
    if not os.path.isdir(folder):
        raise ValueError(f"Folder not found: '{folder}'")

    paths = sorted(
        glob.glob(os.path.join(folder, "*.raw"))
        + glob.glob(os.path.join(folder, "**", "*.raw"), recursive=True),
        key=lambda p: os.path.basename(p),
    )

    if not paths:
        raise ValueError(
            f"No .raw files found in '{folder}'.\n"
            "Ensure the path points to the folder containing the .raw slice files."
        )

    expected_bytes = width * height * np.dtype(dtype).itemsize
    images: List[np.ndarray] = []
    skipped = 0

    for p in paths:
        file_size = os.path.getsize(p)
        if file_size != expected_bytes:
            skipped += 1
            continue
        raw = np.fromfile(p, dtype=np.dtype(dtype)).reshape((height, width))
        # Window CT values to soft-tissue range and scale to uint8
        raw_f = raw.astype(np.float32)
        lo, hi = np.percentile(raw_f, 1), np.percentile(raw_f, 99)
        scaled = np.clip((raw_f - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
        images.append(scaled)

    if not images:
        hint = (
            f"Tried dtype='{dtype}', width={width}, height={height}.\n"
            f"Each file should be exactly {expected_bytes} bytes "
            f"({width}×{height}×{np.dtype(dtype).itemsize}).\n"
            f"Found {len(paths)} .raw files, skipped {skipped} due to size mismatch."
        )
        raise ValueError(f"No valid .raw slices could be loaded.\n{hint}")

    return images, paths


# ═════════════════════════════════════════════════════════════════════════════
# SLICE SELECTION METHODS
# ═════════════════════════════════════════════════════════════════════════════

def uniform_sampling(
    images: List[np.ndarray],
    n_select: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """Select n_select evenly-spaced slices from the volume."""
    n = min(n_select, len(images))
    idx = np.linspace(0, len(images) - 1, n, dtype=int).tolist()
    return [images[i] for i in idx], idx


def _entropy(img: np.ndarray) -> float:
    """Shannon entropy of a grayscale image's pixel-intensity histogram."""
    hist = cv2.calcHist([img.astype(np.uint8)], [0], None, [256], [0, 256]).flatten()
    p = hist / (hist.sum() + 1e-9)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def entropy_selection(
    images: List[np.ndarray],
    n_select: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """Select top-n_select slices ranked by Shannon entropy (most informative first)."""
    n = min(n_select, len(images))
    scores = np.array([_entropy(img) for img in images])
    ranked = np.argsort(scores)[::-1]
    idx = sorted(ranked[:n].tolist())  # restore volume order
    return [images[i] for i in idx], idx


# ═════════════════════════════════════════════════════════════════════════════
# VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════

LIGHT_BG   = "#ffffff"
TEXT_COLOR = "#374151"
MUTED      = "#9ca3af"
ACCENT     = "#4f46e5"


def _display_grid(
    images: List[np.ndarray],
    indices: List[int],
    title: str,
    n_display: int,
) -> plt.Figure:
    """Render a neat grid of CT slices on a white figure."""
    n_disp = min(n_display, len(images))
    pick   = np.linspace(0, len(images) - 1, n_disp, dtype=int).tolist()
    imgs   = [images[p] for p in pick]
    idxs   = [indices[p] for p in pick]

    ncols = min(n_disp, 5)
    nrows = (n_disp + ncols - 1) // ncols

    fig = plt.figure(
        figsize=(ncols * 2.5, nrows * 2.5 + 0.5),
        facecolor=LIGHT_BG,
    )
    fig.suptitle(title, color=TEXT_COLOR, fontsize=10, fontweight="600")

    gs = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=0.4, wspace=0.08)

    for k, (img, orig) in enumerate(zip(imgs, idxs)):
        r, c = divmod(k, ncols)
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(img, cmap="gray", aspect="equal")
        ax.set_title(f"#{orig}", color=MUTED, fontsize=7)
        ax.axis("off")
        # light border
        for spine in ax.spines.values():
            spine.set_edgecolor("#e2e8f0")
            spine.set_linewidth(0.6)

    # hide unused cells
    for k in range(n_disp, nrows * ncols):
        r, c = divmod(k, ncols)
        ax = fig.add_subplot(gs[r, c])
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def _entropy_chart(
    images: List[np.ndarray],
    selected_idx: List[int],
) -> plt.Figure:
    """Bar chart of per-slice entropy with selected slices highlighted."""
    ents = [_entropy(img) for img in images]
    x    = np.arange(len(ents))
    colors = [
        ACCENT if i in set(selected_idx) else "#e0e7ff"
        for i in range(len(ents))
    ]

    fig, ax = plt.subplots(figsize=(10, 2.6), facecolor=LIGHT_BG)
    ax.set_facecolor("#fafbff")
    ax.bar(x, ents, color=colors, width=1.0, linewidth=0, zorder=2)
    ax.grid(axis="y", color="#f1f5f9", linewidth=0.8, zorder=1)
    ax.set_xlabel("Slice index", color=MUTED, fontsize=8)
    ax.set_ylabel("Entropy (bits)", color=MUTED, fontsize=8)
    ax.set_title(
        "Per-Slice Shannon Entropy  —  selected slices in indigo",
        color=TEXT_COLOR, fontsize=9,
    )
    ax.tick_params(colors=MUTED, labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#e2e8f0")

    # Legend
    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor=ACCENT,    label="Selected"),
        Patch(facecolor="#e0e7ff", label="Not selected"),
    ]
    ax.legend(handles=legend, fontsize=7, frameon=False, loc="upper right")

    plt.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown("## Configuration")
        st.markdown("---")

        # ── Dataset ──────────────────────────────────────────────
        st.markdown("**Dataset**")
        dataset = st.selectbox(
            "Dataset",
            ["LIDC-IDRI  (PNG slices)", "LUNA16  (RAW slices)"],
            label_visibility="collapsed",
        )
        is_luna = dataset.startswith("LUNA16")

        st.markdown("---")

        # ── Folder path ──────────────────────────────────────────
        hint = (
            r"e.g. C:\data\luna\scan_001"
            if is_luna
            else r"e.g. C:\data\lidc\patient_001\images"
        )
        st.markdown("**Folder path (paste here)**")
        folder_path = st.text_input(
            "Folder path",
            value="",
            placeholder=hint,
            label_visibility="collapsed",
            help="Paste the full path to the folder containing slices.",
        )

        # ── RAW parameters (LUNA only) ────────────────────────────
        if is_luna:
            st.markdown("---")
            st.markdown("**RAW slice dimensions**")
            col_w, col_h = st.columns(2)
            with col_w:
                raw_width  = st.number_input("Width",  min_value=32, max_value=2048, value=512, step=1)
            with col_h:
                raw_height = st.number_input("Height", min_value=32, max_value=2048, value=512, step=1)

            raw_dtype = st.selectbox(
                "Dtype",
                ["int16", "uint16", "float32", "uint8"],
                index=0,
                help="Binary data type of each voxel in the .raw file."
            )
        else:
            raw_width = raw_height = 512
            raw_dtype = "int16"

        st.markdown("---")

        # ── Method ───────────────────────────────────────────────
        st.markdown("**Selection Method**")
        method = st.radio(
            "Method",
            ["Uniform Sampling", "Entropy-Based Selection"],
            label_visibility="collapsed",
        )

        st.markdown("---")

        # ── Slice counts ─────────────────────────────────────────
        st.markdown("**Slices to select**")
        n_select = st.slider(
            "Slices to select", 2, 100, 20, 1,
            label_visibility="collapsed",
            help="Number of slices to retain after reduction.",
        )

        st.markdown("**Slices to display**")
        n_display = st.slider(
            "Slices to display", 1, 25, 10, 1,
            label_visibility="collapsed",
            help="Maximum slices rendered in the visualisation grid.",
        )

        st.markdown("---")
        run = st.button("Run Analysis", use_container_width=True, type="primary")

        st.markdown(
            "<br><span style='font-size:0.7rem;color:#cbd5e1;'>"
            "Sparse Slice Selection &nbsp;·&nbsp; Capstone Demo"
            "</span>",
            unsafe_allow_html=True,
        )

    return {
        "dataset":    dataset,
        "is_luna":    is_luna,
        "folder":     folder_path.strip(),
        "raw_width":  int(raw_width)  if is_luna else 512,
        "raw_height": int(raw_height) if is_luna else 512,
        "raw_dtype":  raw_dtype       if is_luna else "int16",
        "method":     method,
        "n_select":   n_select,
        "n_display":  n_display,
        "run":        run,
    }


# ═════════════════════════════════════════════════════════════════════════════
# METRIC CARDS
# ═════════════════════════════════════════════════════════════════════════════

def render_metrics(total: int, selected: int, method: str) -> None:
    pct = 100.0 * (1 - selected / total) if total > 0 else 0.0
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-label">Total Slices</div>
            <div class="metric-value">{total}</div>
            <div class="metric-sub">Full volume loaded</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Selected Slices</div>
            <div class="metric-value">{selected}</div>
            <div class="metric-sub">{method}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Data Reduction</div>
            <div class="metric-value">{pct:.1f}%</div>
            <div class="metric-sub">Slices eliminated</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── Page header ─────────────────────────────────────────────
    st.markdown("""
    <div class="page-header">
        <div style="margin-bottom:0.7rem;">
            <span class="badge">LUNA16</span>
            <span class="badge">LIDC-IDRI</span>
            <span class="badge">Capstone</span>
        </div>
        <div class="page-title">Sparse Slice Selection for CT Scans</div>
        <div class="page-subtitle">
            Reduce volumetric CT data to the most informative cross-sections using
            uniform or entropy-based slice selection methods.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Controls ────────────────────────────────────────────────
    cfg = render_sidebar()

    # ── Idle state ──────────────────────────────────────────────
    if not cfg["run"]:
        st.markdown("""
        <div class="info-box">
            Paste the path to your slice folder in the sidebar, configure the
            parameters, and click <strong>Run Analysis</strong> to begin.
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("#### Uniform Sampling")
            st.markdown(
                "Selects slices at equal intervals across the full volume. "
                "Gives a balanced spatial overview without content-aware decisions. "
                "Fast and deterministic."
            )
            st.markdown("#### Entropy-Based Selection")
            st.markdown(
                "Ranks each slice by its Shannon entropy — a measure of pixel "
                "intensity diversity. Slices with higher entropy contain more "
                "structural detail and are preferentially retained."
            )

        with col2:
            st.markdown("#### Expected folder structure")
            st.markdown("""
<div class="structure-box">
<b>LIDC-IDRI (PNG)</b><br>
&nbsp;&nbsp;C:\\data\\lidc\\patient_001\\ ← paste this<br>
&nbsp;&nbsp;&nbsp;&nbsp;slice_001.png<br>
&nbsp;&nbsp;&nbsp;&nbsp;slice_002.png<br>
&nbsp;&nbsp;&nbsp;&nbsp;...<br>
<br>
<b>LUNA16 (RAW)</b><br>
&nbsp;&nbsp;C:\\data\\luna\\scan_001\\ ← paste this<br>
&nbsp;&nbsp;&nbsp;&nbsp;0001.raw<br>
&nbsp;&nbsp;&nbsp;&nbsp;0002.raw<br>
&nbsp;&nbsp;&nbsp;&nbsp;...
</div>
""", unsafe_allow_html=True)

        return

    # ── Validate path ────────────────────────────────────────────
    if not cfg["folder"]:
        st.markdown(
            '<div class="warn-box">Please paste a folder path in the sidebar.</div>',
            unsafe_allow_html=True,
        )
        return

    # ── Load slices ──────────────────────────────────────────────
    with st.spinner("Loading slices from disk..."):
        try:
            if cfg["is_luna"]:
                images, paths = load_luna_raw_slices(
                    cfg["folder"],
                    cfg["raw_width"],
                    cfg["raw_height"],
                    cfg["raw_dtype"],
                )
            else:
                images, paths = load_lidc_slices(cfg["folder"])
        except ValueError as exc:
            st.error(str(exc))
            return

    total = len(images)
    st.markdown(
        f'<div class="success-box">Loaded <strong>{total} slices</strong> from '
        f'<code>{cfg["folder"]}</code></div>',
        unsafe_allow_html=True,
    )

    # ── Apply selection ──────────────────────────────────────────
    with st.spinner("Applying selection method..."):
        if cfg["method"] == "Uniform Sampling":
            sel_imgs, sel_idx = uniform_sampling(images, cfg["n_select"])
        else:
            sel_imgs, sel_idx = entropy_selection(images, cfg["n_select"])

    # ── Metrics ──────────────────────────────────────────────────
    st.markdown('<div class="section-label">Summary</div>', unsafe_allow_html=True)
    render_metrics(total, len(sel_imgs), cfg["method"])

    # ── Entropy chart ────────────────────────────────────────────
    if cfg["method"] == "Entropy-Based Selection":
        st.markdown('<div class="section-label">Entropy Profile</div>', unsafe_allow_html=True)
        with st.spinner("Computing entropy scores..."):
            fig_e = _entropy_chart(images, sel_idx)
        st.pyplot(fig_e, use_container_width=True)
        plt.close(fig_e)

    st.markdown("---")

    # ── Slice grids ──────────────────────────────────────────────
    st.markdown('<div class="section-label">Visualisation</div>', unsafe_allow_html=True)

    col_orig, col_sel = st.columns(2, gap="large")

    with col_orig:
        st.markdown(
            f'<div class="method-chip">Original Volume</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"Showing {min(cfg['n_display'], total)} of {total} slices (uniform sample)")
        ref_imgs, ref_idx = uniform_sampling(images, cfg["n_display"])
        fig_orig = _display_grid(
            ref_imgs, ref_idx,
            title=f"Original  ({total} slices total)",
            n_display=cfg["n_display"],
        )
        st.pyplot(fig_orig, use_container_width=True)
        plt.close(fig_orig)

    with col_sel:
        st.markdown(
            f'<div class="method-chip">{cfg["method"]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"Showing {min(cfg['n_display'], len(sel_imgs))} of {len(sel_imgs)} selected slices")
        fig_sel = _display_grid(
            sel_imgs, sel_idx,
            title=f"Selected  ({len(sel_imgs)} of {total} slices)",
            n_display=cfg["n_display"],
        )
        st.pyplot(fig_sel, use_container_width=True)
        plt.close(fig_sel)

    st.markdown("---")

    # ── Index expander ───────────────────────────────────────────
    with st.expander("Selected Slice Indices", expanded=False):
        st.write(
            f"{len(sel_idx)} indices selected out of {total}:"
        )
        st.code(str(sel_idx), language="python")

    # ── File list expander ───────────────────────────────────────
    with st.expander("Loaded File List", expanded=False):
        for i, p in enumerate(paths):
            st.text(f"[{i:04d}]  {os.path.basename(p)}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
