# -*- coding: utf-8 -*-
"""
Module 1: Phép Biến Đổi Màu (color_transform.py)
Cài đặt thủ công đầy đủ các thuật toán biến đổi mức xám và màu sắc:

1. Chuyển đổi ảnh màu BGR sang Đa mức xám (Grayscale):
   f(x,y) = 0.299 * R(x,y) + 0.587 * G(x,y) + 0.114 * B(x,y)
2. Biến đổi tuyến tính mức xám (Linear Grayscale Transformation):
   g(x,y) = a * f(x,y) + b
3. Biến đổi co giãn dải mức xám (Contrast Stretching):
   g(x,y) = ((g2 - g1) / (f2 - f1)) * (f(x,y) - f1) + g1
4. Biến đổi phi tuyến Logarithm:
   g(x,y) = c * log(1 + |f(x,y)|), với c = 255 / log(1 + max(f))
5. Biến đổi phi tuyến Lũy thừa (Gamma Correction):
   g(x,y) = c * [f(x,y)]^gamma
6. Cân bằng lược đồ xám (Histogram Equalization) - Quy trình 5 bước nguyên bản.
"""

import math
import cv2
import numpy as np


def bgr_to_grayscale(image_bgr: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi ảnh màu 3 kênh (B, G, R) sang ảnh đa mức xám (Grayscale) 1 kênh
    theo công thức độ chói chuẩn ITU-R BT.601:
        Y = 0.299 * R + 0.587 * G + 0.114 * B
    """
    if image_bgr.ndim == 2:
        return image_bgr.copy()

    rows, cols, _ = image_bgr.shape
    gray = np.zeros((rows, cols), dtype=np.uint8)

    # Duyệt từng điểm ảnh (y, x) và tính tổ hợp tuyến tính 3 kênh B, G, R
    for y in range(rows):
        for x in range(cols):
            b = float(image_bgr[y, x, 0])
            g = float(image_bgr[y, x, 1])
            r = float(image_bgr[y, x, 2])
            val = round(0.299 * r + 0.587 * g + 0.114 * b)
            # Giới hạn giá trị trong đoạn [0, 255]
            if val < 0:
                val = 0
            elif val > 255:
                val = 255
            gray[y, x] = val

    return gray


def linear_transform(image: np.ndarray, a: float = 1.2, b: float = 30.0) -> np.ndarray:
    """
    1.1. Biến đổi tuyến tính mức xám:
        g(x,y) = a * f(x,y) + b
    Trong đó:
        - f(x,y): Giá trị mức xám của điểm ảnh gốc tại tọa độ (x,y).
        - g(x,y): Giá trị mức xám của điểm ảnh kết quả (cắt ngưỡng về [0, 255]).
        - a > 0 : Hệ số điều chỉnh độ tương phản (Contrast). a > 1 tăng tương phản, 0 < a < 1 giảm tương phản.
        - b     : Hệ số điều chỉnh độ sáng (Brightness). b > 0 làm sáng ảnh, b < 0 làm tối ảnh.
    """
    rows, cols = image.shape[:2]
    result = np.zeros_like(image, dtype=np.uint8)

    for y in range(rows):
        for x in range(cols):
            # Áp dụng phương trình bậc nhất g(x,y) = a * f(x,y) + b
            val = round(a * float(image[y, x]) + b)
            # Cắt ngưỡng (Clamp/Clip) về dải mức xám hợp lệ [0, 255]
            if val < 0:
                val = 0
            elif val > 255:
                val = 255
            result[y, x] = val

    return result


def contrast_stretching(
    image: np.ndarray,
    f1: float = None,
    f2: float = None,
    g1: float = 0.0,
    g2: float = 255.0,
) -> np.ndarray:
    """
    1.1.1. Biến đổi co giãn dải mức xám (Contrast Stretching):
    Ánh xạ dải mức xám gốc [f1, f2] sang dải mức xám mong muốn [g1, g2] theo công thức:
        g(x,y) = ((g2 - g1) / (f2 - f1)) * (f(x,y) - f1) + g1

    Nếu không truyền f1, f2 thì tự động tìm giá trị cực tiểu min(f) và cực đại max(f) của ảnh.
    """
    rows, cols = image.shape[:2]

    # Tìm f1 = min(f) và f2 = max(f) thủ công nếu chưa được chỉ định
    if f1 is None or f2 is None:
        min_val = 255.0
        max_val = 0.0
        for y in range(rows):
            for x in range(cols):
                v = float(image[y, x])
                if v < min_val:
                    min_val = v
                if v > max_val:
                    max_val = v
        if f1 is None:
            f1 = min_val
        if f2 is None:
            f2 = max_val

    # Tránh chia cho 0 khi ảnh đồng nhất một màu (f2 == f1)
    if abs(f2 - f1) < 1e-9:
        return image.copy()

    scale = (g2 - g1) / (f2 - f1)
    result = np.zeros((rows, cols), dtype=np.uint8)

    for y in range(rows):
        for x in range(cols):
            f_xy = float(image[y, x])
            # Công thức nội suy tuyến tính co giãn dải mức xám
            g_xy = scale * (f_xy - f1) + g1
            val = round(g_xy)
            if val < 0:
                val = 0
            elif val > 255:
                val = 255
            result[y, x] = val

    return result


def log_transform(image: np.ndarray, c: float = None) -> np.ndarray:
    """
    1.2.1. Biến đổi phi tuyến Logarithm:
    Mở rộng các giá trị mức xám tối và nén các giá trị mức xám sáng:
        g(x,y) = c * log(1 + |f(x,y)|)
    với hằng số chuẩn hóa:
        c = 255 / log(1 + max(f))
    """
    rows, cols = image.shape[:2]

    # Tìm giá trị mức xám lớn nhất max(f) trên ảnh
    max_f = 0.0
    for y in range(rows):
        for x in range(cols):
            v = abs(float(image[y, x]))
            if v > max_f:
                max_f = v

    # Tính hằng số chuẩn hóa c nếu người dùng không truyền vào
    if c is None:
        c = 255.0 / math.log(1.0 + max_f) if max_f > 0 else 1.0

    result = np.zeros((rows, cols), dtype=np.uint8)
    for y in range(rows):
        for x in range(cols):
            f_xy = abs(float(image[y, x]))
            g_xy = c * math.log(1.0 + f_xy)
            val = round(g_xy)
            if val < 0:
                val = 0
            elif val > 255:
                val = 255
            result[y, x] = val

    return result


def gamma_transform(image: np.ndarray, gamma: float = 0.5, c: float = None) -> np.ndarray:
    """
    1.2.2. Biến đổi Lũy thừa (Gamma Correction):
        g(x,y) = c * [f(x,y)]^gamma
    Trong đó:
        - gamma < 1: Làm sáng các vùng tối (giống biến đổi Log).
        - gamma > 1: Làm tối các vùng sáng và tăng độ tương phản vùng sáng.
        - Mặc định hằng số chuẩn hóa c = 255^(1 - gamma) để ánh xạ [0, 255] -> [0, 255].
    """
    rows, cols = image.shape[:2]
    if c is None:
        # Chuẩn hóa để khi f(x,y) = 255 thì g(x,y) = 255
        c = 255.0 ** (1.0 - gamma)

    result = np.zeros((rows, cols), dtype=np.uint8)
    for y in range(rows):
        for x in range(cols):
            f_xy = float(image[y, x])
            g_xy = c * (f_xy ** gamma)
            val = round(g_xy)
            if val < 0:
                val = 0
            elif val > 255:
                val = 255
            result[y, x] = val

    return result


def histogram_equalization(image: np.ndarray, n_G: int = 256) -> tuple:
    """
    1.3. Cân bằng lược đồ xám (Histogram Equalization):
    Phân bố lại các mức xám sao cho mật độ phân bố xác suất p_g(g) xấp xỉ đều trên toàn dải.
    Thực hiện đúng Quy trình giải thuật 5 bước trong tài liệu lý thuyết:

    Bước 1: Khởi tạo mảng H chiều dài n_G (thường n_G = 256) với giá trị 0.
    Bước 2: Tính Lược đồ xám H: đếm số lần xuất hiện của mỗi mức xám trong ảnh f(x,y) kích thước N x M:
            H[f(x,y)] <- H[f(x,y)] + 1
    Bước 3: Tính Lược đồ tích lũy T (Cumulative Histogram / CDF):
            T[0] = H[0], T[p] = T[p-1] + H[p] (với p = 1, 2, ..., n_G - 1)
    Bước 4: Chuẩn hóa T về đoạn [0, n_G - 1]:
            T[p] = round(((n_G - 1) / (N * M)) * T[p])
    Bước 5: Tạo ảnh kết quả g:
            g(x,y) = T[f(x,y)]

    Trả về:
        (result_image, H_orig, T_norm): Ảnh sau cân bằng, mảng lược đồ xám gốc H, và bảng ánh xạ T.
    """
    rows, cols = image.shape[:2]
    total_pixels = rows * cols  # N x M

    # Bước 1: Khởi tạo mảng H chiều dài n_G = 256 với giá trị 0
    H = [0] * n_G

    # Bước 2: Tính Lược đồ xám H bằng cách duyệt qua mọi điểm ảnh (x, y)
    for y in range(rows):
        for x in range(cols):
            gray_level = int(image[y, x])
            H[gray_level] = H[gray_level] + 1

    # Bước 3: Tính Lược đồ tích lũy T
    T = [0] * n_G
    T[0] = H[0]
    for p in range(1, n_G):
        T[p] = T[p - 1] + H[p]

    # Bước 4: Chuẩn hóa T về đoạn [0, n_G - 1]
    scale_factor = float(n_G - 1) / float(total_pixels)
    T_norm = [0] * n_G
    for p in range(n_G):
        T_norm[p] = int(round(scale_factor * T[p]))
        if T_norm[p] < 0:
            T_norm[p] = 0
        elif T_norm[p] > n_G - 1:
            T_norm[p] = n_G - 1

    # Bước 5: Tạo ảnh kết quả g(x,y) = T[f(x,y)]
    result = np.zeros((rows, cols), dtype=np.uint8)
    for y in range(rows):
        for x in range(cols):
            result[y, x] = T_norm[int(image[y, x])]

    return result, np.array(H, dtype=np.int64), np.array(T_norm, dtype=np.uint8)


def render_histogram_image(
    image: np.ndarray, width: int = 256, height: int = 180, bar_color: tuple = (60, 90, 180)
) -> np.ndarray:
    """
    Hàm phụ trợ vẽ biểu đồ lược đồ xám (Histogram) của một ảnh đa mức xám thành ảnh BGR
    để ghép trực tiếp vào báo cáo đối sánh trước và sau khi cân bằng lược đồ xám.
    """
    H = np.zeros(256, dtype=np.int64)
    rows, cols = image.shape[:2]
    for y in range(rows):
        for x in range(cols):
            H[int(image[y, x])] += 1

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    max_count = int(H.max()) if H.max() > 0 else 1

    for gray_val in range(256):
        bar_h = int(round((H[gray_val] / max_count) * (height - 20)))
        if bar_h > 0:
            cv2.line(
                canvas,
                (gray_val, height - 10),
                (gray_val, height - 10 - bar_h),
                bar_color,
                1,
            )

    # Vẽ trục ngang dưới chân biểu đồ
    cv2.line(canvas, (0, height - 10), (width - 1, height - 10), (40, 40, 40), 1)
    return canvas


# ==============================================================================
# CÁC HÀM ĐỐI CHIẾU TƯƠNG ỨNG SỬ DỤNG THƯ VIỆN CHUẨN OPENCV
# ==============================================================================

def opencv_linear_transform(image: np.ndarray, a: float = 1.2, b: float = 30.0) -> np.ndarray:
    """Biến đổi tuyến tính bằng hàm chuẩn cv2.convertScaleAbs hoặc cv2.addWeighted."""
    # Lưu ý cv2.convertScaleAbs lấy trị tuyệt đối |a*f + b|; để đúng chuẩn cắt ngưỡng [0,255]:
    res = cv2.addWeighted(image.astype(np.float32), a, np.zeros_like(image, dtype=np.float32), 0, b)
    return np.clip(res, 0, 255).astype(np.uint8)


def opencv_contrast_stretching(image: np.ndarray, g1: int = 0, g2: int = 255) -> np.ndarray:
    """Co giãn độ tương phản tuyến tính min-max bằng hàm chuẩn cv2.normalize."""
    return cv2.normalize(image, None, alpha=g1, beta=g2, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def opencv_gamma_transform(image: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """Biến đổi Gamma trong OpenCV thông qua bảng tra cứu cv2.LUT."""
    c = 255.0 ** (1.0 - gamma)
    lut = np.array([np.clip(round(c * (i ** gamma)), 0, 255) for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lut)


def opencv_log_transform(image: np.ndarray) -> np.ndarray:
    """Biến đổi Logarithm trong OpenCV thông qua bảng tra cứu cv2.LUT."""
    max_f = float(np.max(image))
    c = 255.0 / math.log(1.0 + max_f) if max_f > 0 else 1.0
    lut = np.array([np.clip(round(c * math.log(1.0 + i)), 0, 255) for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lut)


def opencv_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Cân bằng lược đồ xám bằng hàm có sẵn cv2.equalizeHist của OpenCV."""
    return cv2.equalizeHist(image)

