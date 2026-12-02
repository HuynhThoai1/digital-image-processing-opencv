# -*- coding: utf-8 -*-
"""
Chương trình chính (main.py)

Chức năng:
1. Chuẩn bị bộ ảnh mẫu chuẩn trong `product/sample_images/`.
2. Chạy thực nghiệm và đo hiệu năng (Benchmark) toàn bộ 4 nhóm thuật toán:
   - Nhóm 1: Biến đổi màu (Tuyến tính, Co giãn tương phản, Log, Gamma, Cân bằng lược đồ xám 5 bước)
   - Nhóm 2: Biến đổi hình học (Affine: Tịnh tiến, Thu phóng, Xoay, Trượt; Ánh xạ thuận & Ánh xạ ngược
             với nội suy Nearest Neighbor và Bilinear)
   - Nhóm 3: Làm trơn ảnh (Đầy đủ 7 thuật toán: Box, Gaussian, Median, Constrained Averaging,
             Gradient-weighted, Rotated Mask, MMSE)
   - Nhóm 4: Phát hiện biên cạnh (Đầy đủ các toán tử: Prewitt, Sobel, Frei-Chen, Roberts,
             Laplace, LoG Mexican Hat, Canny 5 bước)
3. Xuất toàn bộ ảnh ghép lưới đối sánh trực quan vào `product/results/figures/`
   và bảng số liệu LaTeX (`.tex`) / Markdown (`.md`) vào `product/results/` phục vụ báo cáo Overleaf.

Cách chạy:
    python main.py --group all
"""

import os
import argparse
import math
import cv2
import numpy as np

from modules import (
    color_transform as ct,
    geometric_transform as gt,
    smoothing as sm,
    edge_detection as ed,
    evaluation as ev,
    utils,
)


def run_color_experiments(
    sample_paths: dict, figures_dir: str, records: list, repeats: int = 3
) -> None:
    """Thực thi và đánh giá Nhóm 1: Phép Biến Đổi Màu."""
    print("\n[1/4] Đang thực thi Nhóm 1: Phép Biến Đổi Màu (Color Transformation)...")
    img_color = utils.load_color(sample_paths["color"])
    img_gray = utils.load_grayscale(sample_paths["gray"])
    img_low = utils.load_grayscale(sample_paths["low_contrast"])

    # 1.0. Chuyển đổi BGR -> Grayscale
    custom_gray, t_c = ev.benchmark_function(ct.bgr_to_grayscale, img_color, repeats=repeats)
    cv_gray, t_o = ev.benchmark_function(cv2.cvtColor, img_color, cv2.COLOR_BGR2GRAY, repeats=repeats)
    records.append(
        ev.evaluate_pair("BGR to Grayscale", "1. Màu sắc", custom_gray, cv_gray, t_c, t_o, "vs cv2.cvtColor")
    )

    # 1.1. Biến đổi tuyến tính mức xám g = a*f + b
    lin_custom, t_c = ev.benchmark_function(ct.linear_transform, img_gray, 1.25, 25.0, repeats=repeats)
    lin_cv, t_o = ev.benchmark_function(ct.opencv_linear_transform, img_gray, 1.25, 25.0, repeats=repeats)
    records.append(
        ev.evaluate_pair("Linear (a=1.25, b=25)", "1. Màu sắc", lin_custom, lin_cv, t_c, t_o, "vs cv2.addWeighted")
    )

    # 1.1.1. Co giãn dải mức xám (Contrast Stretching) trên ảnh độ tương phản thấp
    cs_custom, t_c = ev.benchmark_function(ct.contrast_stretching, img_low, repeats=repeats)
    cs_cv, t_o = ev.benchmark_function(ct.opencv_contrast_stretching, img_low, repeats=repeats)
    records.append(
        ev.evaluate_pair("Contrast Stretching", "1. Màu sắc", cs_custom, cs_cv, t_c, t_o, "vs cv2.normalize")
    )

    # 1.2.1. Biến đổi phi tuyến Logarithm
    log_custom, t_c = ev.benchmark_function(ct.log_transform, img_gray, repeats=repeats)
    log_cv, t_o = ev.benchmark_function(ct.opencv_log_transform, img_gray, repeats=repeats)
    records.append(
        ev.evaluate_pair("Logarithm Transform", "1. Màu sắc", log_custom, log_cv, t_c, t_o, "vs cv2.LUT (Log)")
    )

    # 1.2.2. Biến đổi Lũy thừa (Gamma Correction) với gamma = 0.5 (làm sáng) và gamma = 2.0 (làm tối)
    gam05_custom, t_c = ev.benchmark_function(ct.gamma_transform, img_gray, 0.5, repeats=repeats)
    gam05_cv, t_o = ev.benchmark_function(ct.opencv_gamma_transform, img_gray, 0.5, repeats=repeats)
    records.append(
        ev.evaluate_pair("Gamma (gamma=0.5)", "1. Màu sắc", gam05_custom, gam05_cv, t_c, t_o, "vs cv2.LUT (Gamma)")
    )

    gam20_custom, _ = ev.benchmark_function(ct.gamma_transform, img_gray, 2.0, repeats=repeats)

    # 1.3. Cân bằng lược đồ xám (Histogram Equalization - 5 bước)
    (he_custom, _, _), t_c = ev.benchmark_function(ct.histogram_equalization, img_low, repeats=repeats)
    he_cv, t_o = ev.benchmark_function(ct.opencv_histogram_equalization, img_low, repeats=repeats)
    records.append(
        ev.evaluate_pair("Histogram Equalization", "1. Màu sắc", he_custom, he_cv, t_c, t_o, "vs cv2.equalizeHist")
    )

    # Xuất Hình 01: Tổng hợp các phép biến đổi mức xám tuyến tính & phi tuyến
    grid1 = utils.create_comparison_grid(
        images=[img_gray, lin_custom, cs_custom, log_custom, gam05_custom, gam20_custom],
        titles=[
            "Original Grayscale",
            "Linear (a=1.25, b=25)",
            "Contrast Stretching",
            "Log Transform",
            "Gamma (gamma=0.5)",
            "Gamma (gamma=2.0)",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "01_color_linear_log_gamma.png"), grid1)

    # Xuất Hình 02: Cân bằng lược đồ xám 5 bước kèm biểu đồ Histogram trước & sau
    hist_low = ct.render_histogram_image(img_low, bar_color=(80, 80, 190))
    hist_he_custom = ct.render_histogram_image(he_custom, bar_color=(50, 150, 60))
    hist_he_cv = ct.render_histogram_image(he_cv, bar_color=(180, 90, 40))

    grid2 = utils.create_comparison_grid(
        images=[img_low, he_custom, he_cv, hist_low, hist_he_custom, hist_he_cv],
        titles=[
            "Low Contrast Input",
            "Custom HistEqual (5-step)",
            "OpenCV equalizeHist",
            "Histogram (Input)",
            "Histogram (Custom)",
            "Histogram (OpenCV)",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "02_color_histogram_equalization.png"), grid2)


def run_geometric_experiments(
    sample_paths: dict, figures_dir: str, records: list, repeats: int = 3
) -> None:
    """Thực thi và đánh giá Nhóm 2: Phép Biến Đổi Hình Học."""
    print("[2/4] Đang thực thi Nhóm 2: Phép Biến Đổi Hình Học (Geometric Transformation)...")
    img_gray = utils.load_grayscale(sample_paths["gray"])
    rows, cols = img_gray.shape[:2]
    center = (cols / 2.0, rows / 2.0)

    # Ma trận xoay 30 độ kết hợp phóng đại 1.25 lần quanh tâm để kiểm thử nội suy & lỗ trống
    M_rot_scale = gt.create_rotation_matrix(angle_deg=30.0, center=center, scale=1.25)

    # Minh họa Ánh xạ thuận (Forward Mapping) xuất hiện lỗ trống (gaps)
    fwd_img = gt.forward_mapping(img_gray, M_rot_scale)

    # 2.1. Ánh xạ ngược (Backward Mapping) + Nội suy Nearest Neighbor
    bwd_nearest, t_c = ev.benchmark_function(
        gt.affine_backward_mapping, img_gray, M_rot_scale, None, "nearest", repeats=repeats
    )
    cv_nearest, t_o = ev.benchmark_function(
        gt.opencv_affine_transform, img_gray, M_rot_scale, None, "nearest", repeats=repeats
    )
    records.append(
        ev.evaluate_pair(
            "Affine Nearest Neighbor", "2. Hình học", bwd_nearest, cv_nearest, t_c, t_o, "vs cv2.warpAffine (NEAREST)"
        )
    )

    # 2.2. Ánh xạ ngược (Backward Mapping) + Nội suy Song tuyến tính (Bilinear)
    bwd_bilinear, t_c = ev.benchmark_function(
        gt.affine_backward_mapping, img_gray, M_rot_scale, None, "bilinear", repeats=repeats
    )
    cv_bilinear, t_o = ev.benchmark_function(
        gt.opencv_affine_transform, img_gray, M_rot_scale, None, "bilinear", repeats=repeats
    )
    records.append(
        ev.evaluate_pair(
            "Affine Bilinear Interp", "2. Hình học", bwd_bilinear, cv_bilinear, t_c, t_o, "vs cv2.warpAffine (LINEAR)"
        )
    )

    # Các phép biến đổi hình học cơ bản khác: Tịnh tiến, Thu phóng, Xoay thuần, Biến dạng trượt (Shear)
    M_trans = gt.create_translation_matrix(tx=22.0, ty=18.0)
    M_scale = gt.create_scaling_matrix(sx=1.35, sy=0.85, center=center)
    M_rot = gt.create_rotation_matrix(angle_deg=-25.0, center=center, scale=1.0)
    M_shear = gt.create_shear_matrix(shx=0.25, shy=0.10)

    img_trans = gt.affine_backward_mapping(img_gray, M_trans, interpolation="bilinear")
    img_scale = gt.affine_backward_mapping(img_gray, M_scale, interpolation="bilinear")
    img_rot = gt.affine_backward_mapping(img_gray, M_rot, interpolation="bilinear")
    img_shear = gt.affine_backward_mapping(img_gray, M_shear, interpolation="bilinear")

    # Xuất Hình 03: Đối sánh Ánh xạ thuận (bị lỗ trống) vs Ánh xạ ngược (Nearest & Bilinear) vs OpenCV
    grid3 = utils.create_comparison_grid(
        images=[img_gray, fwd_img, bwd_nearest, bwd_bilinear, cv_nearest, cv_bilinear],
        titles=[
            "Original Image",
            "Forward Map (Gaps/Holes)",
            "Backward Map (Nearest)",
            "Backward Map (Bilinear)",
            "OpenCV (INTER_NEAREST)",
            "OpenCV (INTER_LINEAR)",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "03_geometric_forward_vs_backward.png"), grid3)

    # Xuất Hình 04: Tổng hợp các phép biến đổi Affine cơ bản
    grid4 = utils.create_comparison_grid(
        images=[img_gray, img_trans, img_scale, img_rot, img_shear, bwd_bilinear],
        titles=[
            "Original Image",
            "Translation (dx=22, dy=18)",
            "Scaling (sx=1.35, sy=0.85)",
            "Rotation (-25 deg)",
            "Shearing (shx=0.25, shy=0.1)",
            "Rot(30 deg) + Scale(1.25)",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "04_geometric_affine_operations.png"), grid4)


def run_smoothing_experiments(
    sample_paths: dict, figures_dir: str, records: list, repeats: int = 3
) -> None:
    """Thực thi và đánh giá Nhóm 3: Đầy đủ 7 Thuật Toán Làm Trơn Ảnh."""
    print("[3/4] Đang thực thi Nhóm 3: Đầy đủ 7 Thuật Toán Làm Trơn Ảnh (Image Smoothing)...")
    img_clean = utils.load_grayscale(sample_paths["gray"])
    img_sp = utils.load_grayscale(sample_paths["salt_pepper"])
    img_gn = utils.load_grayscale(sample_paths["gaussian_noise"])

    # --- A. Thử nghiệm 7 thuật toán trên ảnh nhiễu muối tiêu (Salt & Pepper) ---
    sp_box, t_box = ev.benchmark_function(sm.box_filter, img_sp, 3, repeats=repeats)
    sp_cv_box, t_cv_box = ev.benchmark_function(sm.opencv_box_filter, img_sp, 3, repeats=repeats)
    records.append(
        ev.evaluate_pair("3.1 Box Filter (3x3)", "3. Làm trơn", sp_box, sp_cv_box, t_box, t_cv_box, "vs cv2.blur")
    )

    sp_gauss, t_gauss = ev.benchmark_function(sm.gaussian_filter, img_sp, 3, 1.0, repeats=repeats)
    sp_cv_gauss, t_cv_gauss = ev.benchmark_function(sm.opencv_gaussian_filter, img_sp, 3, 1.0, repeats=repeats)
    records.append(
        ev.evaluate_pair(
            "3.2 Gaussian Filter (3x3)", "3. Làm trơn", sp_gauss, sp_cv_gauss, t_gauss, t_cv_gauss, "vs cv2.GaussianBlur"
        )
    )

    sp_med, t_med = ev.benchmark_function(sm.median_filter, img_sp, 3, repeats=repeats)
    sp_cv_med, t_cv_med = ev.benchmark_function(sm.opencv_median_filter, img_sp, 3, repeats=repeats)
    records.append(
        ev.evaluate_pair(
            "3.3 Median Filter (3x3)", "3. Làm trơn", sp_med, sp_cv_med, t_med, t_cv_med, "vs cv2.medianBlur"
        )
    )

    sp_const, t_const = ev.benchmark_function(
        sm.constrained_averaging_filter, img_sp, 3, 15.0, 240.0, repeats=repeats
    )
    records.append(
        ev.evaluate_pair(
            "3.4 Constrained Averaging",
            "3. Làm trơn",
            sp_const,
            img_clean,
            t_const,
            None,
            "vs Clean Image (Salt&Pepper)",
        )
    )

    sp_grad = sm.gradient_weighted_filter(img_sp, 3)
    sp_rot = sm.rotated_mask_filter(img_sp)
    sp_mmse = sm.mmse_filter(img_sp, 3)

    # --- B. Thử nghiệm 7 thuật toán trên ảnh nhiễu Gaussian (sigma = 20, sigma^2 = 400) ---
    gn_box = sm.box_filter(img_gn, 3)
    gn_gauss = sm.gaussian_filter(img_gn, 3, 1.0)
    gn_med = sm.median_filter(img_gn, 3)
    gn_const = sm.constrained_averaging_filter(img_gn, 3, 15.0, 240.0)

    gn_grad, t_grad = ev.benchmark_function(sm.gradient_weighted_filter, img_gn, 3, repeats=repeats)
    records.append(
        ev.evaluate_pair(
            "3.5 Gradient-Weighted",
            "3. Làm trơn",
            gn_grad,
            img_clean,
            t_grad,
            None,
            "vs Clean Image (Gaussian Noise)",
        )
    )

    gn_rot, t_rot = ev.benchmark_function(sm.rotated_mask_filter, img_gn, repeats=repeats)
    records.append(
        ev.evaluate_pair(
            "3.6 Rotated Mask (8 masks)",
            "3. Làm trơn",
            gn_rot,
            img_clean,
            t_rot,
            None,
            "vs Clean Image (Gaussian Noise)",
        )
    )

    gn_mmse, t_mmse = ev.benchmark_function(sm.mmse_filter, img_gn, 3, 400.0, repeats=repeats)
    records.append(
        ev.evaluate_pair(
            "3.7 MMSE Filter (3x3)",
            "3. Làm trơn",
            gn_mmse,
            img_clean,
            t_mmse,
            None,
            "vs Clean Image (Gaussian Noise)",
        )
    )

    # Xuất Hình 05: Đầy đủ 7 thuật toán làm trơn trên ảnh nhiễu Muối Tiêu (Salt & Pepper)
    grid5 = utils.create_comparison_grid(
        images=[
            img_clean,
            img_sp,
            sp_box,
            sp_gauss,
            sp_med,
            sp_const,
            sp_grad,
            sp_rot,
            sp_mmse,
        ],
        titles=[
            "Clean Original",
            "Salt & Pepper Noisy",
            "1. Box Filter (3x3)",
            "2. Gaussian Filter (3x3)",
            "3. Median Filter (3x3)",
            "4. Constrained Averaging",
            "5. Gradient-Weighted",
            "6. Rotated Mask Filter",
            "7. MMSE Filter",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "05_smoothing_7_algorithms_salt_pepper.png"), grid5)

    # Xuất Hình 06: Đầy đủ 7 thuật toán làm trơn trên ảnh nhiễu Gaussian (sigma=20)
    grid6 = utils.create_comparison_grid(
        images=[
            img_clean,
            img_gn,
            gn_box,
            gn_gauss,
            gn_med,
            gn_const,
            gn_grad,
            gn_rot,
            gn_mmse,
        ],
        titles=[
            "Clean Original",
            "Gaussian Noisy (sigma=20)",
            "1. Box Filter (3x3)",
            "2. Gaussian Filter (3x3)",
            "3. Median Filter (3x3)",
            "4. Constrained Averaging",
            "5. Gradient-Weighted",
            "6. Rotated Mask Filter",
            "7. MMSE Filter",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "06_smoothing_7_algorithms_gaussian_noise.png"), grid6)

    # Xuất Hình 07: Đối sánh trực tiếp Custom vs OpenCV cho Box, Gaussian, Median
    grid7 = utils.create_comparison_grid(
        images=[sp_box, sp_gauss, sp_med, sp_cv_box, sp_cv_gauss, sp_cv_med],
        titles=[
            "Custom Box Filter",
            "Custom Gaussian Filter",
            "Custom Median Filter",
            "OpenCV cv2.blur",
            "OpenCV cv2.GaussianBlur",
            "OpenCV cv2.medianBlur",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "07_smoothing_custom_vs_opencv.png"), grid7)


def run_edge_experiments(
    sample_paths: dict, figures_dir: str, records: list, repeats: int = 3
) -> None:
    """Thực thi và đánh giá Nhóm 4: Đầy đủ các Thuật Toán Phát Hiện Biên Cạnh."""
    print("[4/4] Đang thực thi Nhóm 4: Đầy đủ các Thuật Toán Phát Hiện Biên Cạnh (Edge Detection)...")
    img_gray = utils.load_grayscale(sample_paths["gray"])

    # 4.1.1. Toán tử Prewitt (k = 1)
    (prewitt_u8, _, _, _, _), t_pre = ev.benchmark_function(ed.prewitt_edge, img_gray, repeats=repeats)
    cv_prewitt, t_cv_pre = ev.benchmark_function(ed.opencv_filter2d_gradient, img_gray, 1.0, repeats=repeats)
    records.append(
        ev.evaluate_pair("4.1 Prewitt (k=1)", "4. Biên cạnh", prewitt_u8, cv_prewitt, t_pre, t_cv_pre, "vs cv2.filter2D")
    )

    # 4.1.2. Toán tử Sobel (k = 2)
    (sobel_u8, _, _, _, _), t_sob = ev.benchmark_function(ed.sobel_edge, img_gray, repeats=repeats)
    cv_sobel, t_cv_sob = ev.benchmark_function(ed.opencv_sobel_edge, img_gray, repeats=repeats)
    records.append(
        ev.evaluate_pair("4.2 Sobel (k=2)", "4. Biên cạnh", sobel_u8, cv_sobel, t_sob, t_cv_sob, "vs cv2.Sobel")
    )

    # 4.1.3. Toán tử Frei-Chen (k = sqrt(2))
    (freichen_u8, _, _, _, _), t_fc = ev.benchmark_function(ed.freichen_edge, img_gray, repeats=repeats)
    cv_freichen, t_cv_fc = ev.benchmark_function(
        ed.opencv_filter2d_gradient, img_gray, math.sqrt(2.0), repeats=repeats
    )
    records.append(
        ev.evaluate_pair(
            "4.3 Frei-Chen (k=sqrt(2))", "4. Biên cạnh", freichen_u8, cv_freichen, t_fc, t_cv_fc, "vs cv2.filter2D"
        )
    )

    # 4.1.4. Toán tử Roberts (2x2)
    (roberts_u8, _, _, _, _), t_rob = ev.benchmark_function(ed.roberts_edge, img_gray, repeats=repeats)
    cv_roberts, t_cv_rob = ev.benchmark_function(ed.opencv_roberts_edge, img_gray, repeats=repeats)
    records.append(
        ev.evaluate_pair("4.4 Roberts (2x2)", "4. Biên cạnh", roberts_u8, cv_roberts, t_rob, t_cv_rob, "vs cv2.filter2D")
    )

    # 4.2.1. Toán tử Laplace (3x3)
    (lap_u8, _), t_lap = ev.benchmark_function(ed.laplace_edge, img_gray, repeats=repeats)
    cv_lap, t_cv_lap = ev.benchmark_function(ed.opencv_laplace_edge, img_gray, repeats=repeats)
    records.append(
        ev.evaluate_pair("4.5 Laplace (3x3)", "4. Biên cạnh", lap_u8, cv_lap, t_lap, t_cv_lap, "vs cv2.Laplacian")
    )

    # 4.2.2. Toán tử Laplace of Gaussian - LoG (Mexican Hat 5x5)
    (log_u8, _, _), t_log = ev.benchmark_function(ed.log_edge, img_gray, 5, 1.0, repeats=repeats)
    cv_log, t_cv_log = ev.benchmark_function(ed.opencv_log_edge, img_gray, 5, 1.0, repeats=repeats)
    records.append(
        ev.evaluate_pair("4.6 LoG (Mexican Hat)", "4. Biên cạnh", log_u8, cv_log, t_log, t_cv_log, "vs cv2.filter2D (LoG)")
    )

    # 4.3. Phương pháp Canny đầy đủ 5 bước
    canny_res, t_can = ev.benchmark_function(ed.canny_edge, img_gray, 50.0, 120.0, 5, 1.0, repeats=repeats)
    canny_u8 = canny_res["edges"]
    cv_canny, t_cv_can = ev.benchmark_function(ed.opencv_canny_edge, img_gray, 50.0, 120.0, 5, 1.0, repeats=repeats)
    records.append(
        ev.evaluate_pair("4.7 Canny (5-Step)", "4. Biên cạnh", canny_u8, cv_canny, t_can, t_cv_can, "vs cv2.Canny")
    )

    # Xuất Hình 08: Các toán tử Gradient bậc 1 (Prewitt, Sobel, Frei-Chen, Roberts) & Đạo hàm bậc 2 (Laplace, LoG)
    grid8 = utils.create_comparison_grid(
        images=[
            img_gray,
            prewitt_u8,
            sobel_u8,
            freichen_u8,
            roberts_u8,
            lap_u8,
            log_u8,
            cv_sobel,
            cv_lap,
        ],
        titles=[
            "Original Grayscale",
            "Prewitt (k=1)",
            "Sobel (k=2)",
            "Frei-Chen (k=sqrt(2))",
            "Roberts (2x2)",
            "Laplace (3x3)",
            "LoG (Mexican Hat 5x5)",
            "OpenCV cv2.Sobel",
            "OpenCV cv2.Laplacian",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "08_edge_first_and_second_order.png"), grid8)

    # Xuất Hình 09: Quy trình 5 bước của Canny Edge Detector & So sánh với cv2.Canny
    grid9 = utils.create_comparison_grid(
        images=[
            canny_res["step1_smoothed"],
            canny_res["step2_magnitude"],
            canny_res["step3_nms"],
            canny_res["step4_thresholded"],
            canny_res["step5_final"],
            cv_canny,
        ],
        titles=[
            "Step 1: Gaussian Smooth",
            "Step 2: Sobel Magnitude",
            "Step 3: NMS (Thinning)",
            "Step 4: Double Threshold",
            "Step 5: Edge Tracking (Custom)",
            "OpenCV cv2.Canny",
        ],
        cols=3,
    )
    cv2.imwrite(os.path.join(figures_dir, "09_edge_canny_5_steps.png"), grid9)


def main():
    parser = argparse.ArgumentParser(
        description="Bài tập thực hành #01 - Xử lý ảnh số cơ bản với thư viện OpenCV"
    )
    parser.add_argument(
        "--group",
        type=str,
        default="all",
        choices=["all", "color", "geometric", "smoothing", "edge"],
        help="Chọn nhóm thuật toán cần chạy (mặc định: all)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Số lần lặp để tính trung bình thời gian thực thi (mặc định: 3)",
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    sample_dir = os.path.join(base_dir, "sample_images")
    results_dir = os.path.join(base_dir, "results")
    figures_dir = os.path.join(results_dir, "figures")
    utils.ensure_dir(sample_dir)
    utils.ensure_dir(figures_dir)

    print("======================================================================")
    print("  BÀI TẬP THỰC HÀNH #01: XỬ LÝ ẢNH SỐ CƠ BẢN VỚI THƯ VIỆN OPENCV")
    print("======================================================================")
    sample_paths = utils.prepare_sample_images(sample_dir)
    print(f"[+] Đã chuẩn bị bộ ảnh thử nghiệm tại: {sample_dir}")

    records = []

    if args.group in ("all", "color"):
        run_color_experiments(sample_paths, figures_dir, records, repeats=args.repeats)

    if args.group in ("all", "geometric"):
        run_geometric_experiments(sample_paths, figures_dir, records, repeats=args.repeats)

    if args.group in ("all", "smoothing"):
        run_smoothing_experiments(sample_paths, figures_dir, records, repeats=args.repeats)

    if args.group in ("all", "edge"):
        run_edge_experiments(sample_paths, figures_dir, records, repeats=args.repeats)

    # Xuất báo cáo tổng hợp Markdown & Bảng LaTeX cho Overleaf
    md_path = os.path.join(results_dir, "benchmark_summary.md")
    tex_bench_path = os.path.join(results_dir, "benchmark_table.tex")
    tex_eval_path = os.path.join(results_dir, "self_evaluation_table.tex")

    ev.export_markdown_report(records, md_path)
    ev.export_latex_tables(records, tex_bench_path, tex_eval_path)

    print("\n======================================================================")
    print("  HOÀN TẤT THỰC NGHIỆM & XUẤT KẾT QUẢ")
    print("======================================================================")
    print(f"[+] Ảnh đối sánh trực quan (PNG): {figures_dir}")
    print(f"[+] Bảng tổng hợp Markdown      : {md_path}")
    print(f"[+] Bảng Benchmark LaTeX (.tex) : {tex_bench_path}")
    print(f"[+] Bảng Tự đánh giá LaTeX (.tex): {tex_eval_path}")


if __name__ == "__main__":
    main()

