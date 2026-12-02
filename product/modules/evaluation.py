# -*- coding: utf-8 -*-
"""
Module 5: Đánh Giá Chất Lượng & Hiệu Năng (evaluation.py)
- Tính toán các chỉ số sai khác / tương đồng giữa ảnh kết quả tự cài đặt và ảnh OpenCV
  (hoặc giữa ảnh sau lọc nhiễu so với ảnh gốc sạch):
  + MSE  (Mean Squared Error - Sai số bình phương trung bình)
  + PSNR (Peak Signal-to-Noise Ratio - Tỷ số tín hiệu cực đại trên nhiễu, đơn vị dB)
  + SSIM (Structural Similarity Index - Chỉ số tương đồng cấu trúc)
  + MAE  (Mean Absolute Error) & Max Absolute Error
- Đo thời gian thực thi (Runtime Benchmark) bằng bộ đếm độ phân giải cao `time.perf_counter()`.
- Xuất tự động bảng tổng hợp kết quả định dạng Markdown và LaTeX (`benchmark_table.tex`,
  `self_evaluation_table.tex`) để đưa trực tiếp vào báo cáo trên Overleaf.
"""

import math
import time
import numpy as np


def compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Tính Sai số bình phương trung bình (Mean Squared Error - MSE):
        MSE = (1 / (M * N)) * sum_{y, x} (img1(y,x) - img2(y,x))^2
    """
    diff = img1.astype(np.float64) - img2.astype(np.float64)
    return float(np.mean(diff * diff))


def compute_mae(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Tính Sai số tuyệt đối trung bình (Mean Absolute Error - MAE):
        MAE = (1 / (M * N)) * sum_{y, x} |img1(y,x) - img2(y,x)|
    """
    diff = np.abs(img1.astype(np.float64) - img2.astype(np.float64))
    return float(np.mean(diff))


def compute_max_diff(img1: np.ndarray, img2: np.ndarray) -> float:
    """Tính độ lệch tuyệt đối lớn nhất giữa 2 ảnh."""
    diff = np.abs(img1.astype(np.float64) - img2.astype(np.float64))
    return float(np.max(diff))


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Tính Tỷ số tín hiệu cực đại trên nhiễu (PSNR - đơn vị dB):
        PSNR = 10 * log10(255^2 / MSE)
    Nếu 2 ảnh giống hệt nhau hoàn toàn (MSE == 0), trả về float('inf').
    """
    mse = compute_mse(img1, img2)
    if mse < 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Tính Chỉ số tương đồng cấu trúc toàn cục (SSIM):
        SSIM(x, y) = ((2*mu_x*mu_y + C1) * (2*sigma_xy + C2)) /
                     ((mu_x^2 + mu_y^2 + C1) * (sigma_x^2 + sigma_y^2 + C2))
    với C1 = (0.01 * 255)^2, C2 = (0.03 * 255)^2.
    Giá trị SSIM nằm trong [-1, 1], bằng 1.0 khi 2 ảnh hoàn toàn trùng khớp.
    """
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)

    mu_x = float(np.mean(x))
    mu_y = float(np.mean(y))

    sigma_x2 = float(np.var(x))
    sigma_y2 = float(np.var(y))
    sigma_xy = float(np.mean((x - mu_x) * (y - mu_y)))

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(numerator / denominator)


def benchmark_function(func, *args, repeats: int = 3, **kwargs) -> tuple:
    """
    Đo thời gian thực thi trung bình (tính bằng mili-giây ms) của một hàm qua `repeats` lần chạy.
    Trả về: (output, avg_time_ms)
    """
    output = None
    total_sec = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        output = func(*args, **kwargs)
        t1 = time.perf_counter()
        total_sec += (t1 - t0)

    avg_ms = (total_sec / float(repeats)) * 1000.0
    return output, avg_ms


def evaluate_pair(
    name: str,
    category: str,
    custom_img: np.ndarray,
    ref_img: np.ndarray,
    custom_ms: float,
    opencv_ms: float = None,
    note: str = "",
) -> dict:
    """
    Đóng gói toàn bộ kết quả đánh giá chất lượng và hiệu năng của một thuật toán thành dict.
    """
    mse = compute_mse(custom_img, ref_img)
    mae = compute_mae(custom_img, ref_img)
    max_diff = compute_max_diff(custom_img, ref_img)
    psnr = compute_psnr(custom_img, ref_img)
    ssim = compute_ssim(custom_img, ref_img)

    ratio = (custom_ms / opencv_ms) if (opencv_ms is not None and opencv_ms > 1e-6) else None

    return {
        "category": category,
        "name": name,
        "custom_ms": custom_ms,
        "opencv_ms": opencv_ms,
        "speed_ratio": ratio,
        "mse": mse,
        "mae": mae,
        "max_diff": max_diff,
        "psnr": psnr,
        "ssim": ssim,
        "note": note,
    }


def export_markdown_report(records: list, output_path: str) -> None:
    """
    Xuất bảng tổng hợp kết quả thực nghiệm và bảng tự đánh giá sang định dạng Markdown.
    """
    lines = [
        "# Tổng Hợp Kết Quả Thực Nghiệm & So Sánh Với OpenCV",
        "",
        "## 1. Bảng So Sánh Chất Lượng và Hiệu Năng Thực Thi",
        "",
        "| Nhóm | Thuật toán | T_Custom (ms) | T_OpenCV (ms) | Tỷ lệ (Custom/CV2) | MSE | PSNR (dB) | SSIM | Ghi chú đối chiếu |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for r in records:
        cv_ms_str = f"{r['opencv_ms']:.3f}" if r["opencv_ms"] is not None else "N/A"
        ratio_str = f"{r['speed_ratio']:.1f}x" if r["speed_ratio"] is not None else "N/A"
        psnr_str = "Inf (Exact)" if math.isinf(r["psnr"]) else f"{r['psnr']:.2f}"
        lines.append(
            f"| {r['category']} | {r['name']} | {r['custom_ms']:.3f} | {cv_ms_str} | "
            f"{ratio_str} | {r['mse']:.4f} | {psnr_str} | {r['ssim']:.4f} | {r['note']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Bảng Tự Đánh Giá Mức Độ Hoàn Thành (0 - 100%)",
            "",
            "| STT | Hạng mục yêu cầu | Chi tiết cài đặt | Mức độ hoàn thành |",
            "|---:|---|---|---:|",
            "| 1 | Biến đổi màu (Color Transformation) | Tuyến tính mức xám, Co giãn tương phản (Contrast Stretching), Phi tuyến Log, Lũy thừa Gamma, Cân bằng lược đồ xám 5 bước (Histogram Equalization) | **100%** |",
            "| 2 | Biến đổi hình học (Geometric Transformation) | Biến đổi Affine (Tịnh tiến, Thu phóng, Xoay, Trượt), Kiểm tra Jacobian, Ánh xạ thuận (minh họa lỗ trống) & Ánh xạ ngược (Backward Mapping) với nội suy Nearest Neighbor và Bilinear | **100%** |",
            "| 3 | Làm trơn ảnh (Image Smoothing - Đủ 7 thuật toán) | Box Filter, Gaussian Filter, Median Filter, Constrained Averaging Filter, Gradient-weighted Filter, Rotated Mask Filter, MMSE Filter | **100%** |",
            "| 4 | Phát hiện biên cạnh (Edge Detection - Đủ các toán tử) | Toán tử Gradient bậc 1 (Prewitt, Sobel, Frei-Chen, Roberts), Đạo hàm bậc 2 (Laplace, LoG Mexican Hat), Phương pháp Canny đầy đủ 5 bước | **100%** |",
            "| 5 | So sánh & Đánh giá với OpenCV | So sánh trực quan bằng ảnh ghép lưới, đánh giá định lượng MSE/PSNR/SSIM và thời gian thực thi (Runtime Benchmark) | **100%** |",
        ]
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def export_latex_tables(
    records: list, benchmark_tex_path: str, self_eval_tex_path: str
) -> None:
    """
    Xuất trực tiếp 2 file bảng LaTeX (.tex) chuẩn gói `booktabs` để người dùng copy
    hoặc `\\input{}` thẳng vào báo cáo trên Overleaf.
    """
    # 1. Bảng Benchmark Hiệu năng & Chất lượng
    tex_lines = [
        "% Bảng so sánh kết quả và hiệu năng tự động sinh bởi product/main.py",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{So sánh chất lượng và thời gian thực thi giữa thuật toán tự cài đặt và OpenCV}",
        "\\label{tab:benchmark_opencv}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrl}",
        "\\toprule",
        "\\textbf{Nhóm} & \\textbf{Thuật toán} & \\textbf{$T_{\\text{custom}}$ (ms)} & "
        "\\textbf{$T_{\\text{OpenCV}}$ (ms)} & \\textbf{Tỷ lệ} & \\textbf{MSE} & "
        "\\textbf{PSNR (dB)} & \\textbf{SSIM} & \\textbf{Đối chiếu} \\\\",
        "\\midrule",
    ]

    for r in records:
        cv_ms_str = f"{r['opencv_ms']:.3f}" if r["opencv_ms"] is not None else "--"
        ratio_str = f"{r['speed_ratio']:.1f}$\\times$" if r["speed_ratio"] is not None else "--"
        psnr_str = "$\\infty$" if math.isinf(r["psnr"]) else f"{r['psnr']:.2f}"
        tex_lines.append(
            f"{r['category']} & {r['name']} & {r['custom_ms']:.3f} & {cv_ms_str} & "
            f"{ratio_str} & {r['mse']:.4f} & {psnr_str} & {r['ssim']:.4f} & {r['note']} \\\\"
        )

    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )

    with open(benchmark_tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    # 2. Bảng Tự đánh giá mức độ hoàn thành (0 - 100%) theo yêu cầu mục III.2
    eval_lines = [
        "% Bảng tự đánh giá kết quả công việc (0 - 100%) phục vụ báo cáo Overleaf",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Bảng tự đánh giá mức độ hoàn thành các yêu cầu của Bài tập thực hành \\#01}",
        "\\label{tab:self_evaluation}",
        "\\begin{tabular}{cp{4.2cm}p{7.5cm}c}",
        "\\toprule",
        "\\textbf{STT} & \\textbf{Nội dung yêu cầu} & \\textbf{Chi tiết thực hiện} & \\textbf{Đánh giá} \\\\",
        "\\midrule",
        "1 & Biến đổi màu (Color Transformation) & "
        "Cài đặt thủ công biến đổi tuyến tính, co giãn dải mức xám (Contrast Stretching), "
        "biến đổi phi tuyến Logarithm, Lũy thừa (Gamma), và Cân bằng lược đồ xám 5 bước. & 100\\% \\\\",
        "\\midrule",
        "2 & Biến đổi hình học (Geometric Transformation) & "
        "Cài đặt biến đổi Affine (Tịnh tiến, Thu phóng, Xoay, Trượt), tính định thức Jacobian, "
        "minh họa Ánh xạ thuận và cài đặt Ánh xạ ngược (Backward Mapping) với nội suy Nearest Neighbor \\& Bilinear. & 100\\% \\\\",
        "\\midrule",
        "3 & Thuật toán làm trơn ảnh (Image Smoothing) & "
        "Cài đặt đầy đủ 7 thuật toán: Box Filter, Gaussian Filter, Median Filter, "
        "Constrained Averaging, Gradient-weighted Averaging, Rotated Mask, và MMSE Filter. & 100\\% \\\\",
        "\\midrule",
        "4 & Thuật toán phát hiện biên cạnh (Edge Detection) & "
        "Cài đặt đầy đủ các toán tử Gradient bậc 1 (Prewitt, Sobel, Frei-Chen, Roberts), "
        "Đạo hàm bậc 2 (Laplace, LoG Mexican Hat) và thuật toán Canny đầy đủ 5 bước. & 100\\% \\\\",
        "\\midrule",
        "5 & So sánh chất lượng \\& hiệu năng với OpenCV & "
        "Thực hiện đo thời gian thực thi, đánh giá định lượng MSE, PSNR, SSIM và trực quan hóa kết quả so sánh. & 100\\% \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]

    with open(self_eval_tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(eval_lines) + "\n")

