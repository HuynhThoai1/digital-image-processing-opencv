# Digital Image Processing — From-Scratch Algorithms & OpenCV Benchmarks

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.4-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Course](https://img.shields.io/badge/HCMUS-Digital%20Image%20%26%20Video%20Processing-0052CC)](https://www.hcmus.edu.vn/)

A complete **from-scratch Python implementation** of classical spatial-domain digital image processing algorithms, rigorously verified against **OpenCV** using quantitative fidelity metrics (**MSE**, **PSNR**, **SSIM**) and execution runtime benchmarks. Every core operation—color transformations, homogeneous 2D affine transforms, gray-level interpolation, seven spatial smoothing filters, and first/second-order & Canny edge detectors—is written explicitly at the pixel/matrix level without calling OpenCV's high-level processing functions inside the custom implementations.

> **Full Technical Report (Vietnamese):** [`doc/24120457_report_th01.pdf`](doc/24120457_report_th01.pdf) (LaTeX source in [`report/`](report/))

---

## Key Highlights

- **Color & Point Transformations ([`product/modules/color_transform.py`](product/modules/color_transform.py)):** ITU-R BT.601 grayscale conversion (`bgr_to_grayscale`), linear contrast/brightness adjustment (`linear_transform`), piecewise contrast stretching (`contrast_stretching`), logarithmic dynamic-range compression (`log_transform`), gamma power-law correction (`gamma_transform`), and the canonical 5-step histogram equalization pipeline (`histogram_equalization`).
- **Geometric Transformations & Interpolation ([`product/modules/geometric_transform.py`](product/modules/geometric_transform.py)):** $3 \times 3$ homogeneous affine matrices (`create_translation_matrix`, `create_scaling_matrix`, `create_rotation_matrix`, `create_shear_matrix`), Jacobian invertibility verification ($J \neq 0$) and inverse matrix computation (`compute_jacobian_and_inverse`), forward mapping gap demonstration (`forward_mapping`), inverse mapping (`affine_backward_mapping`), plus Nearest Neighbor (`interpolate_nearest`) and Bilinear (`interpolate_bilinear`) gray-level interpolation.
- **Image Smoothing — All 7 Spatial Filters ([`product/modules/smoothing.py`](product/modules/smoothing.py)):** Box filter (`box_filter`), self-generated 2D isotropic Gaussian filter (`gaussian_filter`), Median filter (`median_filter`), Constrained Averaging (`constrained_averaging_filter`), edge-preserving Gradient-Weighted averaging (`gradient_weighted_filter`), 8-orientation Nagao–Matsuyama Rotated Mask filter (`rotated_mask_filter`), and adaptive MMSE filter (`mmse_filter`), with custom mirror border reflection (`pad_image_reflect`).
- **Edge Detection ([`product/modules/edge_detection.py`](product/modules/edge_detection.py)):** Unified $3 \times 3$ gradient operator (`general_gradient_3x3`) supporting Prewitt ($k=1$), Sobel ($k=2$), and Frei-Chen ($k=\sqrt{2}$); $2 \times 2$ Roberts cross operator (`roberts_edge`); second-order isotropic Laplace (`laplace_edge`); analytical Mexican-Hat Laplacian of Gaussian (`generate_log_kernel`, `log_edge`); and the full 5-step Canny detector (`canny_edge` with `non_maximal_suppression` and BFS `hysteresis_thresholding_and_tracking`).
- **Quantitative Verification Suite ([`product/modules/evaluation.py`](product/modules/evaluation.py)):** Pure-implementation **MSE**, **PSNR**, and **SSIM** metrics alongside multi-run timing benchmarks and automatic Markdown/LaTeX table export.

---

## Implemented Algorithms Overview

| Group | Module | Algorithms Implemented | OpenCV Reference Baseline |
| :--- | :--- | :--- | :--- |
| **1. Color Transform** | [`color_transform.py`](product/modules/color_transform.py) | BGR $\to$ Grayscale, Linear, Contrast Stretching, Log, Gamma, Histogram Equalization (5-step) | `cvtColor`, `addWeighted`, `normalize`, `LUT`, `equalizeHist` |
| **2. Geometric Transform** | [`geometric_transform.py`](product/modules/geometric_transform.py) | Translation, Scaling, Rotation, Shearing, Jacobian Check, Forward & Backward Mapping, Nearest Neighbor, Bilinear | `warpAffine` (`INTER_NEAREST`, `INTER_LINEAR`) |
| **3. Image Smoothing** | [`smoothing.py`](product/modules/smoothing.py) | Box ($3\times3$), Gaussian ($3\times3$), Median ($3\times3$), Constrained Averaging, Gradient-Weighted, Rotated Mask (8 masks), MMSE ($3\times3$) | `blur`, `GaussianBlur`, `medianBlur`, Clean Ground Truth |
| **4. Edge Detection** | [`edge_detection.py`](product/modules/edge_detection.py) | Prewitt ($k=1$), Sobel ($k=2$), Frei-Chen ($k=\sqrt{2}$), Roberts ($2\times2$), Laplace ($3\times3$), LoG (Mexican Hat), Canny (5-step) | `filter2D`, `Sobel`, `Laplacian`, `Canny` |

---

## Visual Results

### 1. Color Transformations & Histogram Equalization
<p align="center">
  <img src="product/results/figures/01_color_linear_log_gamma.png" alt="Color Point Transformations" width="48%"/>
  <img src="product/results/figures/02_color_histogram_equalization.png" alt="Histogram Equalization" width="48%"/>
</p>

### 2. Geometric Transforms: Forward Mapping Gaps vs. Backward Mapping
<p align="center">
  <img src="product/results/figures/03_geometric_forward_vs_backward.png" alt="Forward vs Backward Mapping" width="48%"/>
  <img src="product/results/figures/04_geometric_affine_operations.png" alt="Affine Transformations" width="48%"/>
</p>

### 3. Spatial Smoothing Filters (Salt & Pepper and Gaussian Noise)
<p align="center">
  <img src="product/results/figures/05_smoothing_7_algorithms_salt_pepper.png" alt="7 Smoothing Algorithms on Salt and Pepper Noise" width="48%"/>
  <img src="product/results/figures/06_smoothing_7_algorithms_gaussian_noise.png" alt="7 Smoothing Algorithms on Gaussian Noise" width="48%"/>
</p>

### 4. Edge Detection & 5-Step Canny Pipeline
<p align="center">
  <img src="product/results/figures/08_edge_first_and_second_order.png" alt="First and Second Order Edge Detectors" width="48%"/>
  <img src="product/results/figures/09_edge_canny_5_steps.png" alt="Canny 5-Step Edge Detection" width="48%"/>
</p>

---

## Quantitative Benchmark Summary

All algorithms were evaluated on $150 \times 150$ test images (detailed in Chapter VI of [`doc/24120457_report_th01.pdf`](doc/24120457_report_th01.pdf)). Almost all deterministic operators match OpenCV bit-for-bit ($\text{MSE} = 0.0000$, $\text{PSNR} = \infty$, $\text{SSIM} = 1.0000$):

| Group | Algorithm | $T_{\text{custom}}$ (ms) | $T_{\text{OpenCV}}$ (ms) | Ratio | MSE | PSNR (dB) | SSIM | Reference |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Color | BGR $\to$ Grayscale | 11.781 | 0.023 | 504.2x | **0.0000** | **$\infty$** | **1.0000** | `cv2.cvtColor` |
| Color | Linear ($a=1.25, b=25$) | 6.186 | 0.079 | 78.3x | 0.3400 | 52.82 | **1.0000** | `cv2.addWeighted` |
| Color | Contrast Stretching | 8.617 | 0.026 | 332.3x | **0.0000** | **$\infty$** | **1.0000** | `cv2.normalize` |
| Color | Logarithm | 10.187 | 1.351 | 7.5x | **0.0000** | **$\infty$** | **1.0000** | `cv2.LUT` |
| Color | Gamma ($\gamma=0.5$) | 7.192 | 1.319 | 5.5x | **0.0000** | **$\infty$** | **1.0000** | `cv2.LUT` |
| Color | Histogram Equalization | 6.098 | 0.029 | 211.5x | **0.0000** | **$\infty$** | **1.0000** | `cv2.equalizeHist` |
| Geometric | Nearest Neighbor | 64.153 | 2.969 | 21.6x | **0.0000** | **$\infty$** | **1.0000** | `cv2.warpAffine` |
| Geometric | Bilinear Interpolation | 74.586 | 0.090 | 825.4x | 27.6855 | 33.71 | 0.9937 | `cv2.warpAffine` |
| Smoothing | Box Filter ($3\times3$) | 91.546 | 0.059 | 1551.6x | **0.0000** | **$\infty$** | **1.0000** | `cv2.blur` |
| Smoothing | Gaussian Filter ($3\times3$) | 106.025 | 0.075 | 1420.0x | 0.0278 | 63.69 | **1.0000** | `cv2.GaussianBlur` |
| Smoothing | Median Filter ($3\times3$) | 91.559 | 0.028 | 3262.2x | 0.8571 | 48.80 | 0.9998 | `cv2.medianBlur` |
| Smoothing | Constrained Averaging | 96.495 | — | — | 8.9694 | 38.60 | 0.9978 | Clean image (S&P) |
| Smoothing | Gradient-Weighted | 150.666 | — | — | 220.47 | 24.70 | 0.9489 | Clean image (Gaussian) |
| Smoothing | Rotated Mask (8 masks) | 603.908 | — | — | 166.21 | 25.92 | 0.9607 | Clean image (Gaussian) |
| Smoothing | MMSE Filter ($3\times3$) | 122.256 | — | — | 102.19 | 28.04 | 0.9753 | Clean image (Gaussian) |
| Edge | Prewitt ($k=1$) | 189.762 | 0.375 | 505.5x | **0.0000** | **$\infty$** | **1.0000** | `cv2.filter2D` |
| Edge | Sobel ($k=2$) | 183.666 | 0.368 | 499.0x | **0.0000** | **$\infty$** | **1.0000** | `cv2.Sobel` |
| Edge | Frei-Chen ($k=\sqrt{2}$) | 186.279 | 0.365 | 510.1x | **0.0000** | **$\infty$** | **1.0000** | `cv2.filter2D` |
| Edge | Roberts ($2\times2$) | 103.070 | 0.350 | 294.5x | **0.0000** | **$\infty$** | **1.0000** | `cv2.filter2D` |
| Edge | Laplace ($3\times3$) | 96.185 | 0.142 | 677.4x | **0.0000** | **$\infty$** | **1.0000** | `cv2.Laplacian` |
| Edge | LoG (Mexican Hat) | 205.090 | 0.294 | 697.0x | **0.0000** | **$\infty$** | **1.0000** | `cv2.filter2D` |
| Edge | Canny (5-Step) | 431.288 | 0.350 | 1231.9x | 127.16 | 27.09 | 0.9892 | `cv2.Canny` |

---

## Repository Structure

```text
digital-image-processing-opencv/
├── doc/
│   └── 24120457_report_th01.pdf          # Compiled 55-page technical report (PDF)
├── product/
│   ├── main.py                           # CLI runner for all experiments & benchmarks
│   ├── demo.ipynb                        # Interactive Jupyter Notebook walkthrough
│   ├── requirements.txt                  # Python dependencies (numpy, opencv-python)
│   ├── README.md                         # Vietnamese module documentation
│   ├── modules/                          # From-scratch algorithm implementations
│   │   ├── __init__.py
│   │   ├── color_transform.py
│   │   ├── geometric_transform.py
│   │   ├── smoothing.py
│   │   ├── edge_detection.py
│   │   ├── evaluation.py
│   │   └── utils.py
│   ├── sample_images/                    # Input and noisy test images (Lenna variants)
│   └── results/                          # Generated figures and benchmark exports
│       ├── figures/                      # 9 comparison grids (.png)
│       ├── benchmark_summary.md
│       ├── benchmark_table.tex
│       └── self_evaluation_table.tex
├── report/                               # Full XeLaTeX technical report sources
│   ├── main.tex
│   ├── references.bib
│   ├── chapters/                         # Chapters 01–07 (.tex)
│   ├── frontmatter/                      # Titlepage, commitment, glossary (.tex)
│   ├── setup/                            # Packages and macros (.tex)
│   ├── images/                           # Report figures and HCMUS logo
│   └── readme.md                         # LaTeX compilation guide
├── .gitignore
└── README.md
```

---

## Quick Start

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/HuynhThoai1/digital-image-processing-opencv.git
   cd digital-image-processing-opencv
   pip install -r product/requirements.txt
   ```

2. **Run all experiments and benchmarks via CLI:**
   ```bash
   python product/main.py --group all --repeats 3
   ```
   You can also run individual algorithm groups (`color`, `geometric`, `smoothing`, `edge`):
   ```bash
   python product/main.py --group edge --repeats 3
   ```

3. **Explore interactively with Jupyter Notebook:**
   Open [`product/demo.ipynb`](product/demo.ipynb) in Jupyter or VS Code to inspect step-by-step outputs and intermediate visualizations.

4. **Compile the LaTeX report locally (optional):**
   ```bash
   cd report
   xelatex main.tex && bibtex main && xelatex main.tex && xelatex main.tex
   ```

---

## Author

- **Huỳnh Chí Thoại** (`24120457`) — Class `24_23`
- **Course:** Digital Image & Video Processing (*Xử lý ảnh số & Video số*) — Lab #01
- **Institution:** Faculty of Information Technology, University of Science, VNU-HCM (HCMUS)
- **Instructors:** Dr. Lý Quốc Ngọc, M.Sc. Nguyễn Mạnh Hùng
