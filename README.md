# 🫁 Sparse Slice Selection for CT Scans

A production-ready Streamlit application for interactively comparing **Uniform Sampling** vs **Entropy-Based Selection** on LUNA16 and LIDC-IDRI CT datasets.

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place your data

```
sparse-slice-selection/
├── app.py
├── requirements.txt
├── data/
│   ├── luna/
│   │   └── sample.mhd        ← your LUNA16 .mhd file (+ .raw alongside it)
│   └── lidc/
│       └── sample/
│           └── images/       ← PNG or JPG slices go here
```

### 3. Run the app

```bash
streamlit run app.py
```

---

## 🛠️ Features

| Feature | Details |
|---|---|
| **Datasets** | LUNA16 (`.mhd`/`.raw` via SimpleITK) · LIDC-IDRI (PNG/JPG folder via OpenCV) |
| **Methods** | Uniform Sampling · Shannon Entropy-Based Selection |
| **Visualisation** | Side-by-side original vs selected slices (dark-themed matplotlib) |
| **Entropy chart** | Per-slice entropy bar chart with selected slices highlighted |
| **Metrics** | Total slices · Selected slices · % reduction |
| **Detail table** | Entropy value + rank for each selected slice |

---

## 📐 Architecture

```
app.py
├── load_luna(mhd_path)           → np.ndarray (N, H, W)
├── load_lidc(folder_path)        → np.ndarray (N, H, W)
├── uniform_sampling(volume, k)   → (selected_vol, indices)
├── entropy_selection(volume, k)  → (selected_vol, indices)
├── _slice_entropy(slice_img)     → float
├── plot_slices(...)              → matplotlib.Figure
└── plot_entropy_bar(...)         → matplotlib.Figure
```

---

## 📝 Notes

- **LUNA16**: the `.raw` file must be in the **same folder** as the `.mhd` file — SimpleITK loads them together automatically.
- **LIDC-IDRI**: all images must be the **same modality** (grayscale). Colour images are converted automatically.
- Entropy is computed as **Shannon entropy** of the pixel intensity histogram (256 bins, range [0, 1]).
