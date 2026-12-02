# -*- coding: utf-8 -*-
"""
Module 3: Thuật Toán Làm Trơn Ảnh (smoothing.py)
Cài đặt thủ công 7 THUẬT TOÁN LÀM TRƠN ẢNH:

1. Toán tử Trung bình (Box Filter)
2. Toán tử Gaussian (Gaussian Filter)
3. Toán tử Trung vị (Median Filter)
4. Toán tử Trung bình có Ràng buộc (Constrained Averaging Filter)
5. Toán tử Trung bình có Trọng số Gradient (Gradient-weighted Averaging Filter)
6. Toán tử Trung bình dựa trên Mặt nạ Quay (Rotated Mask Filter)
7. Toán tử Sai số Bình phương Trung bình Tối tiểu (MMSE Filter)
"""

import math
import cv2
import numpy as np


def pad_image_reflect(image: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    """
    Mở rộng biên ảnh (Padding) theo kiểu đối xứng gương (Reflect/Replicate border)
    thủ công để khi trượt cửa sổ lân cận tại các pixel sát viền không bị tràn chỉ số.
    """
    rows, cols = image.shape[:2]
    padded = np.zeros((rows + 2 * pad_h, cols + 2 * pad_w), dtype=np.float64)

    for y in range(rows + 2 * pad_h):
        # Ánh xạ chỉ số hàng về trong đoạn [0, rows - 1]
        src_y = y - pad_h
        if src_y < 0:
            src_y = -src_y
        elif src_y >= rows:
            src_y = 2 * rows - 2 - src_y
        src_y = max(0, min(rows - 1, src_y))

        for x in range(cols + 2 * pad_w):
            # Ánh xạ chỉ số cột về trong đoạn [0, cols - 1]
            src_x = x - pad_w
            if src_x < 0:
                src_x = -src_x
            elif src_x >= cols:
                src_x = 2 * cols - 2 - src_x
            src_x = max(0, min(cols - 1, src_x))

            padded[y, x] = float(image[src_y, src_x])

    return padded


# ==============================================================================
# 3.1. TOÁN TỬ TRUNG BÌNH (BOX FILTER)
# ==============================================================================

def box_filter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    3.1. Toán tử Trung bình (Box Filter):
    Làm mịn ảnh bằng phép tích chập với mặt nạ đều ksize x ksize (mặc định 3x3):
        g(x,y) = sum_{(i,j) in O} f(x-i, y-j) * h(i,j)
    với mặt nạ 3x3:
        h = (1/9) * [[1, 1, 1],
                     [1, 1, 1],
                     [1, 1, 1]]
    """
    rows, cols = image.shape[:2]
    half = ksize // 2
    n_elements = float(ksize * ksize)

    # Khởi tạo mặt nạ h(i, j) = 1 / (ksize * ksize)
    kernel = [[1.0 / n_elements for _ in range(ksize)] for _ in range(ksize)]
    padded = pad_image_reflect(image, half, half)
    result = np.zeros((rows, cols), dtype=np.uint8)

    for y in range(rows):
        for x in range(cols):
            acc = 0.0
            for i in range(-half, half + 1):
                for j in range(-half, half + 1):
                    acc += padded[y + half - i, x + half - j] * kernel[i + half][j + half]
            val = int(round(acc))
            result[y, x] = max(0, min(255, val))

    return result


# ==============================================================================
# 3.2. TOÁN TỬ GAUSSIAN (GAUSSIAN FILTER)
# ==============================================================================

def generate_gaussian_kernel(ksize: int = 3, sigma: float = 1.0) -> np.ndarray:
    """
    Tự sinh mặt nạ Gaussian 2D kích thước ksize x ksize theo phân bố chuẩn:
        h(i,j) = (1 / (2 * pi * sigma^2)) * exp(-(i^2 + j^2) / (2 * sigma^2))
    Sau đó chuẩn hóa tổng các phần tử của mặt nạ bằng 1 để bảo toàn độ sáng.
    """
    half = ksize // 2
    kernel = np.zeros((ksize, ksize), dtype=np.float64)
    coeff = 1.0 / (2.0 * math.pi * (sigma ** 2))
    denom = 2.0 * (sigma ** 2)
    total = 0.0

    for i in range(-half, half + 1):
        for j in range(-half, half + 1):
            val = coeff * math.exp(-float(i * i + j * j) / denom)
            kernel[i + half, j + half] = val
            total += val

    # Chuẩn hóa để tổng trọng số bằng 1.0
    for r in range(ksize):
        for c in range(ksize):
            kernel[r, c] /= total

    return kernel


def gaussian_filter(image: np.ndarray, ksize: int = 3, sigma: float = 1.0) -> np.ndarray:
    """
    3.2. Toán tử Gaussian (Gaussian Filter):
    Gán trọng số giảm dần theo khoảng cách tới tâm dựa trên phân bố chuẩn 2D:
        h(i,j) = (1 / (2 * pi * sigma^2)) * exp(-(i^2 + j^2) / (2 * sigma^2))
    """
    rows, cols = image.shape[:2]
    half = ksize // 2
    kernel = generate_gaussian_kernel(ksize, sigma)
    padded = pad_image_reflect(image, half, half)
    result = np.zeros((rows, cols), dtype=np.uint8)

    for y in range(rows):
        for x in range(cols):
            acc = 0.0
            for i in range(-half, half + 1):
                for j in range(-half, half + 1):
                    acc += padded[y + half - i, x + half - j] * kernel[i + half, j + half]
            val = int(round(acc))
            result[y, x] = max(0, min(255, val))

    return result


# ==============================================================================
# 3.3. TOÁN TỬ TRUNG VỊ (MEDIAN FILTER)
# ==============================================================================

def median_filter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    3.3. Toán tử Trung vị (Median Filter):
    Sắp xếp mức xám của các điểm ảnh trong vùng lân cận O kích thước n = 2*nu + 1 (n = ksize^2):
        I_1 <= I_2 <= ... <= I_n  ==>  g(x,y) = med{f(x+i, y+j)} = I_{nu + 1}
    Đặc biệt hiệu quả trong việc khử nhiễu muối tiêu (Salt-and-Pepper Noise) mà không làm mờ biên.
    """
    rows, cols = image.shape[:2]
    half = ksize // 2
    padded = pad_image_reflect(image, half, half)
    result = np.zeros((rows, cols), dtype=np.uint8)
    median_idx = (ksize * ksize) // 2  # Chỉ số phần tử chính giữa sau khi sắp xếp (0-based)

    for y in range(rows):
        for x in range(cols):
            # Thu thập n = ksize * ksize điểm ảnh trong vùng lân cận O
            neighborhood = []
            for i in range(-half, half + 1):
                for j in range(-half, half + 1):
                    neighborhood.append(padded[y + half + i, x + half + j])

            # Sắp xếp danh sách mức xám tăng dần: I_1 <= I_2 <= ... <= I_n
            neighborhood.sort()

            # Lấy phần tử trung vị ở vị trí chính giữa
            val = int(round(neighborhood[median_idx]))
            result[y, x] = max(0, min(255, val))

    return result


# ==============================================================================
# 3.4. TOÁN TỬ TRUNG BÌNH CÓ RÀNG BUỘC (CONSTRAINED AVERAGING FILTER)
# ==============================================================================

def constrained_averaging_filter(
    image: np.ndarray, ksize: int = 3, min_gray: float = 15.0, max_gray: float = 240.0
) -> np.ndarray:
    """
    3.4. Toán tử Trung bình có Ràng buộc (Constrained Averaging Filter):
    Theo công thức lý thuyết trên lớp:
        h(i,j) = 1 nếu f(x+i, y+j) không thuộc [min, max] (hoặc thuộc vùng cần lọc),
        h(i,j) = 0 ngược lại.
    Và theo cơ chế lọc nhiễu có điều kiện trên lớp:
    - Nếu điểm ảnh tâm f(x,y) nằm ngoài dải mức xám cho phép [min_gray, max_gray] (ví dụ các điểm
      nhiễu xung muối tiêu cực tiểu <= min_gray hoặc cực đại >= max_gray) hoặc nằm ngoài dải
      [min_neighbor, max_neighbor] của các điểm lân cận bình thường, nó sẽ được thay thế bằng
      trung bình cộng của các điểm lân cận hợp lệ.
    - Ngược lại, nếu điểm ảnh tâm đã nằm trong dải hợp lệ thì giữ nguyên để không làm mờ chi tiết ảnh.
    Đồng thời hỗ trợ tính tổng trọng số mặt nạ h(i,j) đúng theo biểu thức lý thuyết.
    """
    rows, cols = image.shape[:2]
    half = ksize // 2
    padded = pad_image_reflect(image, half, half)
    result = np.zeros((rows, cols), dtype=np.uint8)

    for y in range(rows):
        for x in range(cols):
            center_val = padded[y + half, x + half]

            # Lấy các điểm lân cận xung quanh tâm (x, y)
            valid_neighbors = []
            all_neighbors = []
            for i in range(-half, half + 1):
                for j in range(-half, half + 1):
                    if i == 0 and j == 0:
                        continue
                    v = padded[y + half + i, x + half + j]
                    all_neighbors.append(v)
                    # Các điểm lân cận nằm trong dải mức xám bình thường [min_gray, max_gray]
                    if min_gray <= v <= max_gray:
                        valid_neighbors.append(v)

            # Kiểm tra điều kiện: nếu điểm tâm nằm ngoài dải [min_gray, max_gray]
            # (tức h = 1 cho điểm ngoài dải [min, max]) hoặc vượt ngoài [min, max] của lân cận
            local_min = min(valid_neighbors) if valid_neighbors else min(all_neighbors)
            local_max = max(valid_neighbors) if valid_neighbors else max(all_neighbors)

            if (center_val < min_gray or center_val > max_gray) or (
                center_val < local_min or center_val > local_max
            ):
                # Thay bằng trung bình của các lân cận hợp lệ
                if valid_neighbors:
                    avg_val = sum(valid_neighbors) / float(len(valid_neighbors))
                else:
                    avg_val = sum(all_neighbors) / float(len(all_neighbors))
                result[y, x] = max(0, min(255, int(round(avg_val))))
            else:
                result[y, x] = int(round(center_val))

    return result


# ==============================================================================
# 3.5. TOÁN TỬ TRUNG BÌNH CÓ TRỌNG SỐ GRADIENT (GRADIENT-WEIGHTED AVERAGING)
# ==============================================================================

def gradient_weighted_filter(
    image: np.ndarray, ksize: int = 3, epsilon: float = 1.0
) -> np.ndarray:
    """
    3.5. Toán tử Trung bình có Trọng số Gradient (Gradient-weighted Averaging Filter):
    Bảo toàn biên bằng cách gán trọng số nghịch đảo với độ chênh lệch mức xám so với tâm (m,n):
        delta(i,j) = 1 / (|f(m,n) - f(i,j)| + epsilon)
    Trọng số của các điểm lân cận (i,j) != (m,n):
        h(i,j) = 0.5 * (delta(i,j) / sum_{(i',j') in O} delta(i',j'))
    Và trọng số tại điểm tâm (m,n) là h(m,n) = 0.5 (để tổng toàn bộ mặt nạ bằng 0.5 + 0.5 = 1.0).
    Điểm ảnh kết quả:
        g(m,n) = 0.5 * f(m,n) + sum_{(i,j) in O} h(i,j) * f(i,j)
    """
    rows, cols = image.shape[:2]
    half = ksize // 2
    padded = pad_image_reflect(image, half, half)
    result = np.zeros((rows, cols), dtype=np.uint8)

    for y in range(rows):
        for x in range(cols):
            f_mn = padded[y + half, x + half]  # Giá trị mức xám tại tâm (m, n)

            deltas = []
            neighbors = []
            sum_delta = 0.0

            # Duyệt các điểm lân cận (i, j) xung quanh tâm (m, n)
            for i in range(-half, half + 1):
                for j in range(-half, half + 1):
                    if i == 0 and j == 0:
                        continue
                    f_ij = padded[y + half + i, x + half + j]
                    # Tính delta(i,j) = 1 / (|f(m,n) - f(i,j)| + epsilon)
                    d_ij = 1.0 / (abs(f_mn - f_ij) + epsilon)
                    deltas.append(d_ij)
                    neighbors.append(f_ij)
                    sum_delta += d_ij

            # Tính tổ hợp có trọng số: tâm chiếm 0.5, các lân cận chiếm tổng 0.5
            weighted_neighbors = 0.0
            for d_ij, f_ij in zip(deltas, neighbors):
                h_ij = 0.5 * (d_ij / sum_delta)
                weighted_neighbors += h_ij * f_ij

            g_mn = 0.5 * f_mn + weighted_neighbors
            result[y, x] = max(0, min(255, int(round(g_mn))))

    return result


# ==============================================================================
# 3.6. TOÁN TỬ TRUNG BÌNH DỰA TRÊN MẶT NẠ QUAY (ROTATED MASK FILTER)
# ==============================================================================

def rotated_mask_filter(image: np.ndarray) -> np.ndarray:
    """
    3.6. Toán tử Trung bình dựa trên Mặt nạ Quay (Rotated Mask Averaging Filter):
    Xét 8 mặt nạ con 3x3 xoay quanh pixel (y, x) (nằm trong cửa sổ 5x5 quanh (y, x),
    mỗi mặt nạ R_k (k = 1..8) có tâm dịch đi (dy, dx) in {-1, 0, 1}^2 \\ {(0,0)} nên đều
    bao phủ điểm ảnh (y, x)).
    Với mỗi mặt nạ R_k có n = 9 điểm ảnh:
        - Trung bình: f_bar_k = (1/n) * sum_{(u,v) in R_k} f(u,v)
        - Phương sai: sigma_k^2 = (1/n) * sum_{(u,v) in R_k} [f(u,v) - f_bar_k]^2
    Chọn mặt nạ R_min có phương sai sigma_k^2 nhỏ nhất (vùng đồng nhất nhất, không vắt ngang biên)
    để gán giá trị trung bình cho điểm ảnh kết quả:
        g(y, x) = f_bar_{R_min}
    """
    rows, cols = image.shape[:2]
    # Vì 8 mặt nạ 3x3 xoay quanh (y, x) vươn ra tối đa 2 pixel, ta pad biên bằng 2
    padded = pad_image_reflect(image, 2, 2)
    result = np.zeros((rows, cols), dtype=np.uint8)

    # 8 hướng dịch tâm của 8 mặt nạ 3x3 xoay quanh điểm đang xét
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]
    n_mask = 9.0

    for y in range(rows):
        for x in range(cols):
            py = y + 2
            px = x + 2

            min_variance = float("inf")
            best_mean = padded[py, px]

            # Khảo sát từng mặt nạ R_k trong 8 mặt nạ xoay quanh (py, px)
            for dy, dx in directions:
                cy = py + dy
                cx = px + dx

                # Thu thập 9 điểm ảnh trong mặt nạ 3x3 có tâm tại (cy, cx)
                vals = []
                sum_val = 0.0
                for u in range(-1, 2):
                    for v in range(-1, 2):
                        pixel = padded[cy + u, cx + v]
                        vals.append(pixel)
                        sum_val += pixel

                mean_k = sum_val / n_mask

                # Tính phương sai sigma^2 = (1/n) * sum (f(i,j) - f_bar)^2
                var_k = 0.0
                for pixel in vals:
                    diff = pixel - mean_k
                    var_k += diff * diff
                var_k /= n_mask

                # Cập nhật mặt nạ R_min có phương sai nhỏ nhất
                if var_k < min_variance:
                    min_variance = var_k
                    best_mean = mean_k

            result[y, x] = max(0, min(255, int(round(best_mean))))

    return result


# ==============================================================================
# 3.7. TOÁN TỬ SAI SỐ BÌNH PHƯƠNG TRUNG BÌNH TỐI TIỂU (MMSE FILTER)
# ==============================================================================

def mmse_filter(
    image: np.ndarray, ksize: int = 3, noise_variance: float = None
) -> np.ndarray:
    """
    3.7. Toán tử Sai số Bình phương Trung bình Tối tiểu (Minimum Mean Square Error - MMSE Filter):
    Tối ưu hóa khả năng khôi phục ảnh dựa trên tỷ số giữa phương sai nhiễu sigma_eta^2
    và phương sai cục bộ sigma_f^2 tại lân cận O của mỗi điểm ảnh (x, y):
        g(x,y) = f(x,y) - (sigma_eta^2 / sigma_f^2) * (f(x,y) - f_bar(x,y))
               = (1 - sigma_eta^2 / sigma_f^2) * f(x,y) + (sigma_eta^2 / sigma_f^2) * f_bar(x,y)
    Trong đó:
        - f_bar(x,y): Trung bình cục bộ trong cửa sổ ksize x ksize quanh (x,y).
        - sigma_f^2 : Phương sai cục bộ trong cửa sổ ksize x ksize quanh (x,y).
        - sigma_eta^2: Phương sai nhiễu. Nếu không biết trước (noise_variance=None),
          thuật toán tự động ước lượng sigma_eta^2 bằng trung bình cộng của toàn bộ
          phương sai cục bộ trên ảnh.
        - Khi sigma_f^2 <= sigma_eta^2 (vùng phẳng đồng nhất), tỷ số được giới hạn bằng 1.0,
          lúc đó g(x,y) = f_bar(x,y) (lọc trung bình tối đa để triệt nhiễu).
        - Khi sigma_f^2 >> sigma_eta^2 (vùng biên cạnh có độ biến thiên lớn), tỷ số tiến về 0,
          lúc đó g(x,y) -> f(x,y) (bảo toàn biên cạnh sắc nét).
    """
    rows, cols = image.shape[:2]
    half = ksize // 2
    n_elements = float(ksize * ksize)
    padded = pad_image_reflect(image, half, half)

    # Bước 1: Tính trung bình cục bộ f_bar và phương sai cục bộ sigma_f^2 tại mọi điểm ảnh
    local_mean = np.zeros((rows, cols), dtype=np.float64)
    local_var = np.zeros((rows, cols), dtype=np.float64)

    for y in range(rows):
        for x in range(cols):
            vals = []
            sum_v = 0.0
            for i in range(-half, half + 1):
                for j in range(-half, half + 1):
                    v = padded[y + half + i, x + half + j]
                    vals.append(v)
                    sum_v += v
            mean_xy = sum_v / n_elements
            local_mean[y, x] = mean_xy

            var_xy = 0.0
            for v in vals:
                diff = v - mean_xy
                var_xy += diff * diff
            local_var[y, x] = var_xy / n_elements

    # Bước 2: Ước lượng phương sai nhiễu sigma_eta^2 nếu người dùng không truyền vào
    if noise_variance is None:
        total_var = 0.0
        for y in range(rows):
            for x in range(cols):
                total_var += local_var[y, x]
        noise_variance = total_var / float(rows * cols)

    # Bước 3: Tính ước lượng tối ưu MMSE cho từng điểm ảnh
    result = np.zeros((rows, cols), dtype=np.uint8)
    for y in range(rows):
        for x in range(cols):
            f_xy = float(image[y, x])
            f_bar = local_mean[y, x]
            sigma_f2 = local_var[y, x]

            if sigma_f2 <= noise_variance or sigma_f2 < 1e-9:
                ratio = 1.0
            else:
                ratio = noise_variance / sigma_f2

            g_xy = f_xy - ratio * (f_xy - f_bar)
            result[y, x] = max(0, min(255, int(round(g_xy))))

    return result


# ==============================================================================
# CÁC HÀM ĐỐI CHIẾU TƯƠNG ỨNG SỬ DỤNG THƯ VIỆN CHUẨN OPENCV
# ==============================================================================

def opencv_box_filter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Làm trơn trung bình bằng hàm chuẩn cv2.blur của OpenCV."""
    return cv2.blur(image, (ksize, ksize), borderType=cv2.BORDER_REFLECT_101)


def opencv_gaussian_filter(image: np.ndarray, ksize: int = 3, sigma: float = 1.0) -> np.ndarray:
    """Làm trơn Gaussian bằng hàm chuẩn cv2.GaussianBlur của OpenCV."""
    return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def opencv_median_filter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Lọc trung vị bằng hàm chuẩn cv2.medianBlur của OpenCV."""
    return cv2.medianBlur(image, ksize)
