# -*- coding: utf-8 -*-
"""
Module 4: Thuật Toán Phát Hiện Biên Cạnh (edge_detection.py)
Cài đặt thủ công CÁC THUẬT TOÁN PHÁT HIỆN BIÊN CẠNH:

1. Toán tử Gradient (Đạo hàm bậc nhất):
   - Dạng tổng quát 3x3 với hệ số k:
     + Prewitt (k = 1)
     + Sobel (k = 2)
     + Frei-Chen (k = sqrt(2))
   - Toán tử Roberts (2x2)
2. Toán tử Đạo hàm bậc hai:
   - Toán tử Laplace (3x3)
   - Toán tử Laplace of Gaussian - LoG (Hạt nhân Mexican Hat)
3. Phương pháp Canny (Canny Edge Detector) - Quy trình 5 bước tối ưu:
   - Bước 1: Làm mịn ảnh bằng bộ lọc Gaussian G(x,y,sigma)
   - Bước 2: Tính Biên độ e(x,y) và Hướng cạnh phi(x,y) bằng mặt nạ Sobel
   - Bước 3: Nén phi cực đại (Non-Maximal Suppression - NMS)
   - Bước 4: Phân ngưỡng kép (Hysteresis Thresholding với T_low và T_high)
   - Bước 5: Theo vết liên thông (Edge Tracking by Hysteresis)
"""

import math
from collections import deque
import cv2
import numpy as np

from .smoothing import pad_image_reflect, gaussian_filter


def convolve2d_raw(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Hàm tích chập/tương quan không gian 2D trả về mảng số thực float64 (giữ nguyên dấu âm/dương
    của đạo hàm bậc 1 và bậc 2 trước khi lấy biên độ).
    """
    rows, cols = image.shape[:2]
    kh, kw = kernel.shape
    anchor_y = (kh - 1) // 2
    anchor_x = (kw - 1) // 2
    pad_Size = max(kh, kw)

    padded = pad_image_reflect(image, pad_Size, pad_Size)
    out = np.zeros((rows, cols), dtype=np.float64)

    for y in range(rows):
        for x in range(cols):
            acc = 0.0
            for u in range(kh):
                for v in range(kw):
                    py = y + pad_Size - anchor_y + u
                    px = x + pad_Size - anchor_x + v
                    acc += padded[py, px] * float(kernel[u, v])
            out[y, x] = acc

    return out


def normalize_to_uint8(arr: np.ndarray, clip_only: bool = True) -> np.ndarray:
    """
    Chuyển mảng biên độ số thực về kiểu uint8 [0, 255].
    Nếu clip_only=True thì cắt ngưỡng trực tiếp [0, 255].
    Nếu clip_only=False thì chuẩn hóa min-max về [0, 255].
    """
    rows, cols = arr.shape[:2]
    out = np.zeros((rows, cols), dtype=np.uint8)

    if clip_only:
        for y in range(rows):
            for x in range(cols):
                val = int(round(abs(float(arr[y, x]))))
                out[y, x] = max(0, min(255, val))
    else:
        max_v = float(np.max(np.abs(arr)))
        scale = 255.0 / max_v if max_v > 1e-9 else 1.0
        for y in range(rows):
            for x in range(cols):
                val = int(round(abs(float(arr[y, x])) * scale))
                out[y, x] = max(0, min(255, val))

    return out


# ==============================================================================
# 4.1. TOÁN TỬ GRADIENT (ĐẠO HÀM BẬC NHẤT): PREWITT, SOBEL, FREI-CHEN, ROBERTS
# ==============================================================================

def general_gradient_3x3(
    image: np.ndarray, k: float = 2.0, use_l1_norm: bool = False
) -> tuple:
    """
    4.1.1. Các mặt nạ nhân xấp xỉ Gradient (3x3) dạng tổng quát với hệ số k:
        W_x = [[-1,  0,  1],        W_y = [[-1, -k, -1],
               [-k,  0,  k],               [ 0,  0,  0],
               [-1,  0,  1]]               [ 1,  k,  1]]
    Trong đó:
        - Prewitt  : k = 1
        - Sobel    : k = 2 (Chống nhiễu tốt hơn)
        - Frei-Chen: k = sqrt(2) (Đẳng hướng tốt hơn)

    Tính:
        - Đạo hàm theo phương ngang: f_x = f * W_x
        - Đạo hàm theo phương dọc  : f_y = f * W_y
        - Biên độ Gradient: e(x,y) = sqrt(f_x^2 + f_y^2) (hoặc |f_x| + |f_y| nếu use_l1_norm=True)
        - Hướng cạnh: phi(x,y) = arctan2(f_y, f_x) (radian)

    Trả về:
        (magnitude_uint8, magnitude_float, angle_rad, fx, fy)
    """
    Wx = np.array(
        [
            [-1.0, 0.0, 1.0],
            [-float(k), 0.0, float(k)],
            [-1.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    Wy = np.array(
        [
            [-1.0, -float(k), -1.0],
            [0.0, 0.0, 0.0],
            [1.0, float(k), 1.0],
        ],
        dtype=np.float64,
    )

    fx = convolve2d_raw(image, Wx)
    fy = convolve2d_raw(image, Wy)

    rows, cols = image.shape[:2]
    mag = np.zeros((rows, cols), dtype=np.float64)
    angle = np.zeros((rows, cols), dtype=np.float64)

    for y in range(rows):
        for x in range(cols):
            gx = fx[y, x]
            gy = fy[y, x]
            if use_l1_norm:
                mag[y, x] = abs(gx) + abs(gy)
            else:
                mag[y, x] = math.sqrt(gx * gx + gy * gy)
            angle[y, x] = math.atan2(gy, gx)

    mag_uint8 = normalize_to_uint8(mag, clip_only=True)
    return mag_uint8, mag, angle, fx, fy


def prewitt_edge(image: np.ndarray, use_l1_norm: bool = False) -> tuple:
    """Toán tử Prewitt (3x3) với hệ số k = 1."""
    return general_gradient_3x3(image, k=1.0, use_l1_norm=use_l1_norm)


def sobel_edge(image: np.ndarray, use_l1_norm: bool = False) -> tuple:
    """Toán tử Sobel (3x3) với hệ số k = 2."""
    return general_gradient_3x3(image, k=2.0, use_l1_norm=use_l1_norm)


def freichen_edge(image: np.ndarray, use_l1_norm: bool = False) -> tuple:
    """Toán tử Frei-Chen (3x3) với hệ số k = sqrt(2)."""
    return general_gradient_3x3(image, k=math.sqrt(2.0), use_l1_norm=use_l1_norm)


def roberts_edge(image: np.ndarray, use_l1_norm: bool = False) -> tuple:
    """
    Toán tử chéo Roberts (2x2):
        W_x = [[ 0,  1],        W_y = [[ 1,  0],
               [-1,  0]]               [ 0, -1]]
    Trả về:
        (magnitude_uint8, magnitude_float, angle_rad, fx, fy)
    """
    Wx = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    Wy = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)

    fx = convolve2d_raw(image, Wx)
    fy = convolve2d_raw(image, Wy)

    rows, cols = image.shape[:2]
    mag = np.zeros((rows, cols), dtype=np.float64)
    angle = np.zeros((rows, cols), dtype=np.float64)

    for y in range(rows):
        for x in range(cols):
            gx = fx[y, x]
            gy = fy[y, x]
            if use_l1_norm:
                mag[y, x] = abs(gx) + abs(gy)
            else:
                mag[y, x] = math.sqrt(gx * gx + gy * gy)
            angle[y, x] = math.atan2(gy, gx)

    mag_uint8 = normalize_to_uint8(mag, clip_only=True)
    return mag_uint8, mag, angle, fx, fy


# ==============================================================================
# 4.2. TOÁN TỬ LAPLACE (ĐẠO HÀM BẬC HAI) & LAPLACE OF GAUSSIAN (LoG)
# ==============================================================================

def laplace_edge(image: np.ndarray) -> tuple:
    """
    4.2.1. Toán tử Laplace (Đạo hàm bậc hai):
        nabla^2 f = d^2 f / dx^2 + d^2 f / dy^2
                  ~= f * [[0,  1, 0],
                          [1, -4, 1],
                          [0,  1, 0]]
    Trả về:
        (laplace_uint8, laplace_raw)
    """
    kernel = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, -4.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    raw = convolve2d_raw(image, kernel)
    uint8_img = normalize_to_uint8(raw, clip_only=True)
    return uint8_img, raw


def generate_log_kernel(ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Tự sinh mặt nạ Laplace of Gaussian (LoG) dạng "Mexican Hat" kích thước ksize x ksize
    theo đúng công thức lý thuyết đạo hàm bậc hai của hàm Gaussian 2D:
        nabla^2 G(x,y,sigma) = (1 / (pi * sigma^4)) * ((x^2 + y^2) / (2 * sigma^2) - 1) * exp(-(x^2 + y^2) / (2 * sigma^2))
    Đồng thời dịch trung bình mặt nạ về 0 để đảm bảo tổng các phần tử của mặt nạ đạo hàm bậc hai
    bằng 0 trên vùng ảnh đồng nhất.
    """
    half = ksize // 2
    kernel = np.zeros((ksize, ksize), dtype=np.float64)
    coeff = 1.0 / (math.pi * (sigma ** 4))
    denom = 2.0 * (sigma ** 2)
    sum_val = 0.0

    for y in range(-half, half + 1):
        for x in range(-half, half + 1):
            r2 = float(x * x + y * y)
            val = coeff * ((r2 / denom) - 1.0) * math.exp(-r2 / denom)
            kernel[y + half, x + half] = val
            sum_val += val

    # Đảm bảo tổng các hệ số trong mặt nạ LoG bằng 0
    mean_val = sum_val / float(ksize * ksize)
    for r in range(ksize):
        for c in range(ksize):
            kernel[r, c] -= mean_val

    return kernel


def log_edge(image: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> tuple:
    """
    4.2.2. Toán tử Laplace of Gaussian (LoG):
    Khử nhiễu bằng lọc Gaussian trước khi tính Laplace thông qua tích chập với hạt nhân Mexican Hat:
        nabla^2 [G(x,y,sigma) * f(x,y)] = [nabla^2 G(x,y,sigma)] * f(x,y)
    Trả về:
        (log_uint8, log_raw, log_kernel)
    """
    kernel = generate_log_kernel(ksize=ksize, sigma=sigma)
    raw = convolve2d_raw(image, kernel)
    # Chuẩn hóa biên độ phản hồi LoG về [0, 255] để quan sát trực quan đường biên
    uint8_img = normalize_to_uint8(raw, clip_only=False)
    return uint8_img, raw, kernel


# ==============================================================================
# 4.3. PHƯƠNG PHÁP CANNY (CANNY EDGE DETECTOR - QUY TRÌNH 5 BƯỚC TỐI ƯU)
# ==============================================================================

def non_maximal_suppression(magnitude: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
    """
    Bước 3 của Canny: Nén phi cực đại (Non-Maximal Suppression - NMS).
    Khảo sát 2 pixel kề theo hướng cạnh phi(x,y).
    Hướng góc được quy về khoảng [0, 180) độ và lượng tử hóa vào 4 hướng chính:
        - Hướng 0 độ   ([0, 22.5) hoặc [157.5, 180)): so sánh với 2 lân cận trái - phải (x-1, y) và (x+1, y)
        - Hướng 45 độ  ([22.5, 67.5))               : so sánh với 2 lân cận chéo (x+1, y+1) và (x-1, y-1)
        - Hướng 90 độ  ([67.5, 112.5))              : so sánh với 2 lân cận trên - dưới (x, y-1) và (x, y+1)
        - Hướng 135 độ ([112.5, 157.5))             : so sánh với 2 lân cận chéo (x-1, y+1) và (x+1, y-1)
    Nếu e(x,y) không phải cực đại cục bộ so với 2 điểm kề dọc theo hướng gradient thì gán e(x,y) = 0.
    """
    rows, cols = magnitude.shape[:2]
    nms = np.zeros((rows, cols), dtype=np.float64)

    for y in range(1, rows - 1):
        for x in range(1, cols - 1):
            mag_c = magnitude[y, x]
            if mag_c == 0.0:
                continue

            # Chuyển góc từ radian [-pi, pi] sang độ [0, 180)
            deg = math.degrees(angle_rad[y, x])
            if deg < 0.0:
                deg += 180.0

            # Xác định 2 pixel lân cận q và r dọc theo phương của vector gradient
            if (0.0 <= deg < 22.5) or (157.5 <= deg <= 180.0):
                q = magnitude[y, x + 1]
                r = magnitude[y, x - 1]
            elif 22.5 <= deg < 67.5:
                q = magnitude[y + 1, x + 1]
                r = magnitude[y - 1, x - 1]
            elif 67.5 <= deg < 112.5:
                q = magnitude[y + 1, x]
                r = magnitude[y - 1, x]
            else:  # 112.5 <= deg < 157.5
                q = magnitude[y + 1, x - 1]
                r = magnitude[y - 1, x + 1]

            # Giữ lại nếu mag_c là cực đại cục bộ, ngược lại triệt tiêu về 0
            if mag_c >= q and mag_c >= r:
                nms[y, x] = mag_c
            else:
                nms[y, x] = 0.0

    return nms


def hysteresis_thresholding_and_tracking(
    nms: np.ndarray, t_low: float = 50.0, t_high: float = 120.0
) -> tuple:
    """
    Bước 4 & Bước 5 của Canny:
    - Bước 4 (Phân ngưỡng kép - Hysteresis Thresholding):
        + e(x,y) >= T_high          : Điểm biên chắc chắn (Strong edge = 255)
        + T_low <= e(x,y) < T_high  : Điểm biên yếu (Weak edge = 100)
        + e(x,y) < T_low            : Loại bỏ (0)
    - Bước 5 (Theo vết liên thông - Edge Tracking):
        Giữ lại điểm biên yếu (chuyển thành 255) nếu nó liên thông 8-lân cận trực tiếp
        hoặc gián tiếp với ít nhất một điểm biên chắc chắn. Các điểm biên yếu cô lập bị xóa về 0.
    """
    rows, cols = nms.shape[:2]
    STRONG = 255
    WEAK = 100

    thresholded = np.zeros((rows, cols), dtype=np.uint8)
    queue = deque()

    # Bước 4: Phân ngưỡng kép
    for y in range(rows):
        for x in range(cols):
            val = nms[y, x]
            if val >= t_high:
                thresholded[y, x] = STRONG
                queue.append((y, x))
            elif val >= t_low:
                thresholded[y, x] = WEAK
            else:
                thresholded[y, x] = 0

    # Bước 5: Theo vết liên thông (BFS từ tất cả các điểm Strong Edge)
    tracked = thresholded.copy()
    neighbors_8 = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    while queue:
        cy, cx = queue.popleft()
        for dy, dx in neighbors_8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < rows and 0 <= nx < cols:
                if tracked[ny, nx] == WEAK:
                    tracked[ny, nx] = STRONG
                    queue.append((ny, nx))

    # Loại bỏ các điểm biên yếu còn sót lại (không liên thông với bất kỳ biên mạnh nào)
    final_edges = np.zeros((rows, cols), dtype=np.uint8)
    for y in range(rows):
        for x in range(cols):
            if tracked[y, x] == STRONG:
                final_edges[y, x] = 255

    return final_edges, thresholded


def canny_edge(
    image: np.ndarray,
    t_low: float = 50.0,
    t_high: float = 120.0,
    gaussian_ksize: int = 5,
    sigma: float = 1.0,
) -> dict:
    """
    4.3. Phương pháp Canny (Canny Edge Detector) đầy đủ 5 bước theo lý thuyết:
        1. Làm mịn ảnh bằng bộ lọc Gaussian G(x, y, sigma).
        2. Tính Biên độ e(x,y) và Hướng cạnh phi(x,y) bằng mặt nạ Sobel.
        3. Nén phi cực đại (Non-Maximal Suppression - NMS).
        4. Phân ngưỡng kép (Hysteresis Thresholding) với T_low và T_high.
        5. Theo vết liên thông (Edge Tracking).

    Trả về dict chứa ảnh kết quả cuối cùng ("edges") và kết quả trung gian của từng bước
    để phục vụ minh họa từng bước trong báo cáo và Jupyter Notebook.
    """
    # Bước 1: Làm mịn ảnh bằng bộ lọc Gaussian tự cài đặt
    smoothed = gaussian_filter(image, ksize=gaussian_ksize, sigma=sigma)

    # Bước 2: Tính biên độ & hướng cạnh bằng toán tử Sobel 3x3
    mag_uint8, mag_float, angle_rad, fx, fy = sobel_edge(smoothed, use_l1_norm=False)

    # Bước 3: Nén phi cực đại (NMS)
    nms_float = non_maximal_suppression(mag_float, angle_rad)
    nms_uint8 = normalize_to_uint8(nms_float, clip_only=True)

    # Bước 4 & 5: Phân ngưỡng kép và Theo vết liên thông
    final_edges, double_thresh_map = hysteresis_thresholding_and_tracking(
        nms_float, t_low=t_low, t_high=t_high
    )

    return {
        "edges": final_edges,
        "step1_smoothed": smoothed,
        "step2_magnitude": mag_uint8,
        "step3_nms": nms_uint8,
        "step4_thresholded": double_thresh_map,
        "step5_final": final_edges,
    }


# ==============================================================================
# CÁC HÀM ĐỐI CHIẾU TƯƠNG ỨNG SỬ DỤNG THƯ VIỆN CHUẨN OPENCV
# ==============================================================================

def opencv_sobel_edge(image: np.ndarray) -> np.ndarray:
    """Phát hiện biên Sobel bằng hàm có sẵn cv2.Sobel của OpenCV."""
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    mag = cv2.magnitude(gx, gy)
    return np.clip(np.round(mag), 0, 255).astype(np.uint8)


def opencv_filter2d_gradient(image: np.ndarray, k: float = 1.0) -> np.ndarray:
    """Đối chiếu Prewitt (k=1) / Frei-Chen (k=sqrt(2)) bằng cv2.filter2D của OpenCV."""
    Wx = np.array([[-1.0, 0.0, 1.0], [-k, 0.0, k], [-1.0, 0.0, 1.0]], dtype=np.float64)
    Wy = np.array([[-1.0, -k, -1.0], [0.0, 0.0, 0.0], [1.0, k, 1.0]], dtype=np.float64)
    gx = cv2.filter2D(image, cv2.CV_64F, Wx, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.filter2D(image, cv2.CV_64F, Wy, borderType=cv2.BORDER_REFLECT_101)
    mag = cv2.magnitude(gx, gy)
    return np.clip(np.round(mag), 0, 255).astype(np.uint8)


def opencv_roberts_edge(image: np.ndarray) -> np.ndarray:
    """Đối chiếu toán tử Roberts 2x2 bằng cv2.filter2D của OpenCV."""
    Wx = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    Wy = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    gx = cv2.filter2D(image, cv2.CV_64F, Wx, anchor=(0, 0), borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.filter2D(image, cv2.CV_64F, Wy, anchor=(0, 0), borderType=cv2.BORDER_REFLECT_101)
    mag = cv2.magnitude(gx, gy)
    return np.clip(np.round(mag), 0, 255).astype(np.uint8)


def opencv_laplace_edge(image: np.ndarray) -> np.ndarray:
    """Phát hiện biên Laplace bằng hàm có sẵn cv2.Laplacian(ksize=1) của OpenCV."""
    lap = cv2.Laplacian(image, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(np.round(np.abs(lap)), 0, 255).astype(np.uint8)


def opencv_log_edge(image: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Đối chiếu LoG bằng cv2.GaussianBlur kết hợp cv2.Laplacian hoặc cv2.filter2D với kernel LoG."""
    kernel = generate_log_kernel(ksize=ksize, sigma=sigma)
    raw = cv2.filter2D(image, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
    max_v = float(np.max(np.abs(raw)))
    scale = 255.0 / max_v if max_v > 1e-9 else 1.0
    return np.clip(np.round(np.abs(raw) * scale), 0, 255).astype(np.uint8)


def opencv_canny_edge(
    image: np.ndarray,
    t_low: float = 50.0,
    t_high: float = 120.0,
    gaussian_ksize: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Phát hiện biên Canny bằng cv2.GaussianBlur kết hợp cv2.Canny(L2gradient=True)."""
    blurred = cv2.GaussianBlur(
        image, (gaussian_ksize, gaussian_ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
    )
    return cv2.Canny(blurred, threshold1=t_low, threshold2=t_high, L2gradient=True)
