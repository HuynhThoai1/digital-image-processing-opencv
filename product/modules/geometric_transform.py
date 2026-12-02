# -*- coding: utf-8 -*-
"""
Module 2: Phép Biến Đổi Hình Học (geometric_transform.py)
Cài đặt thủ công đầy đủ các phép biến đổi hình học 2D:

1. Biến đổi vị trí điểm ảnh & Biến đổi Affine (Affine Transformation):
   [x', y', 1]^T = A * [x, y, 1]^T
2. Kiểm tra điều kiện khả nghịch qua định thức Jacobian:
   J = a11 * a22 - a12 * a21 != 0
   và tự tính ma trận nghịch đảo T^{-1} bằng công thức đại số tuyến tính.
3. Minh họa Ánh xạ thuận (Forward Mapping) gây hiện tượng lỗ trống (gaps/holes)
   và Ánh xạ ngược (Backward Mapping): (x, y) = T^{-1}(x', y').
4. Hai phương pháp nội suy mức xám (Gray-level Interpolation):
   - Nội suy láng giềng gần nhất (Nearest Neighbor): f'(x',y') = f(round(x), round(y))
   - Nội suy song tuyến tính (Bilinear Interpolation):
     Đặt l = floor(x), k = floor(y), a = x - l, b = y - k:
     f'(x',y') = (1-a)(1-b)f(l,k) + a(1-b)f(l+1,k) + b(1-a)f(l,k+1) + ab*f(l+1,k+1)
     = f(l,k) + a*[f(l+1,k) - f(l,k)] + b*[f(l,k+1) - f(l,k)] + a*b*Delta
     với Delta = f(l+1,k+1) + f(l,k) - f(l+1,k) - f(l,k+1).
"""

import math
import cv2
import numpy as np


# ==============================================================================
# 1. KHỞI TẠO CÁC MA TRẬN BIẾN ĐỔI AFFINE 3x3 CƠ BẢN (HOMOGENEOUS COORDINATES)
# ==============================================================================

def create_translation_matrix(tx: float, ty: float) -> np.ndarray:
    """
    Tạo ma trận tịnh tiến (Translation) dịch điểm ảnh (x, y) theo vector (tx, ty):
        x' = x + tx
        y' = y + ty
    """
    return np.array(
        [
            [1.0, 0.0, float(tx)],
            [0.0, 1.0, float(ty)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def create_scaling_matrix(
    sx: float, sy: float, center: tuple = (0.0, 0.0)
) -> np.ndarray:
    """
    Tạo ma trận co giãn / thu phóng (Scaling) theo tỉ lệ (sx, sy) quanh tâm `center = (cx, cy)`:
        x' = cx + sx * (x - cx)
        y' = cy + sy * (y - cy)
    """
    cx, cy = float(center[0]), float(center[1])
    return np.array(
        [
            [float(sx), 0.0, cx * (1.0 - float(sx))],
            [0.0, float(sy), cy * (1.0 - float(sy))],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def create_rotation_matrix(
    angle_deg: float, center: tuple = (0.0, 0.0), scale: float = 1.0
) -> np.ndarray:
    """
    Tạo ma trận xoay (Rotation) một góc `angle_deg` (độ, ngược chiều kim đồng hồ theo chuẩn OpenCV)
    quanh tâm `center = (cx, cy)` kết hợp hệ số tỉ lệ `scale`.
    """
    theta = math.radians(angle_deg)
    alpha = scale * math.cos(theta)
    beta = scale * math.sin(theta)
    cx, cy = float(center[0]), float(center[1])

    # Tương thích hoàn toàn với công thức ma trận của cv2.getRotationMatrix2D(center, angle_deg, scale)
    return np.array(
        [
            [alpha, beta, (1.0 - alpha) * cx - beta * cy],
            [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def create_shear_matrix(shx: float = 0.2, shy: float = 0.0) -> np.ndarray:
    """
    Tạo ma trận biến dạng trượt (Shearing):
        x' = x + shx * y
        y' = shy * x + y
    """
    return np.array(
        [
            [1.0, float(shx), 0.0],
            [float(shy), 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# ==============================================================================
# 2. ĐIỀU KIỆN KHẢ NGHỊCH JACOBIAN & NGHỊCH ĐẢO MA TRẬN AFFINE
# ==============================================================================

def compute_jacobian_and_inverse(matrix_3x3: np.ndarray) -> tuple:
    """
    2.1.2. Kiểm tra điều kiện khả nghịch (Jacobian) và tính ma trận ánh xạ ngược T^{-1}.
    Cho ma trận biến đổi Affine:
        [ x' ]   [ a11  a12  a13 ] [ x ]
        [ y' ] = [ a21  a22  a23 ] [ y ]
        [ 1  ]   [  0    0    1  ] [ 1 ]

    Định thức Jacobian:
        J = det([ dx'/dx, dx'/dy ; dy'/dx, dy'/dy ]) = a11 * a22 - a12 * a21

    Phép biến đổi có hàm ngược T^{-1} duy nhất khi và chỉ khi J != 0.
    Trả về: (J, inv_matrix_3x3)
    """
    a11 = float(matrix_3x3[0, 0])
    a12 = float(matrix_3x3[0, 1])
    a13 = float(matrix_3x3[0, 2])
    a21 = float(matrix_3x3[1, 0])
    a22 = float(matrix_3x3[1, 1])
    a23 = float(matrix_3x3[1, 2])

    # Tính định thức Jacobian J
    J = a11 * a22 - a12 * a21
    if abs(J) < 1e-12:
        raise ValueError(f"Phép biến đổi không khả nghịch vì định thức Jacobian J = {J} == 0.")

    # Tính ma trận nghịch đảo T^{-1} tường minh từ định thức J
    inv_a11 = a22 / J
    inv_a12 = -a12 / J
    inv_a13 = (a12 * a23 - a22 * a13) / J

    inv_a21 = -a21 / J
    inv_a22 = a11 / J
    inv_a23 = (a21 * a13 - a11 * a23) / J

    inv_matrix = np.array(
        [
            [inv_a11, inv_a12, inv_a13],
            [inv_a21, inv_a22, inv_a23],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return J, inv_matrix


# ==============================================================================
# 3. CÁC PHƯƠNG PHÁP NỘI SUY MỨC XÁM (INTERPOLATION)
# ==============================================================================

def interpolate_nearest(image: np.ndarray, x: float, y: float) -> float:
    """
    2.2.1. Nội suy láng giềng gần nhất (Nearest Neighbor Interpolation):
        f'(x', y') = f(round(x), round(y))
    Trong đó x là tọa độ cột (ngang), y là tọa độ hàng (dọc) trên ảnh gốc.
    Nếu tọa độ nằm ngoài biên ảnh gốc thì trả về mức xám nền = 0.
    """
    rows, cols = image.shape[:2]
    rx = int(round(x))
    ry = int(round(y))

    if 0 <= ry < rows and 0 <= rx < cols:
        return float(image[ry, rx])
    return 0.0


def interpolate_bilinear(image: np.ndarray, x: float, y: float) -> float:
    """
    2.2.2. Nội suy song tuyến tính (Bilinear Interpolation):
    Đặt l = floor(x), k = floor(y), a = x - l, b = y - k (với a, b thuộc [0, 1)):
    Dạng tổ hợp 4 điểm lân cận:
        f'(x',y') = (1-a)(1-b)f(l,k) + a(1-b)f(l+1,k) + b(1-a)f(l,k+1) + a*b*f(l+1,k+1)
    Tương đương dạng phân tách chênh lệch trong tài liệu lý thuyết:
        f'(x',y') = f(l,k) + a*[f(l+1,k) - f(l,k)] + b*[f(l,k+1) - f(l,k)] + a*b*Delta
    với:
        Delta = f(l+1,k+1) + f(l,k) - f(l+1,k) - f(l,k+1)

    Lưu ý hệ tọa độ mảng ảnh: chỉ số thứ nhất là hàng (k ~ y), chỉ số thứ hai là cột (l ~ x).
    """
    rows, cols = image.shape[:2]

    # Kiểm tra tọa độ thực (x, y) có nằm trong phạm vi ảnh gốc hay không
    if x < 0.0 or x > cols - 1.0 or y < 0.0 or y > rows - 1.0:
        return 0.0

    l = int(math.floor(x))  # Phần nguyên theo trục ngang x
    k = int(math.floor(y))  # Phần nguyên theo trục dọc y

    a = x - float(l)  # Phần lẻ theo phương ngang a in [0, 1)
    b = y - float(k)  # Phần lẻ theo phương dọc b in [0, 1)

    # Xử lý biên phải và biên dưới khi l == cols - 1 hoặc k == rows - 1
    l1 = min(l + 1, cols - 1)
    k1 = min(k + 1, rows - 1)

    # Lấy giá trị mức xám tại 4 điểm lưới lân cận
    f_lk = float(image[k, l])       # f(l, k)
    f_l1k = float(image[k, l1])     # f(l+1, k)
    f_lk1 = float(image[k1, l])     # f(l, k+1)
    f_l1k1 = float(image[k1, l1])   # f(l+1, k+1)

    # Tính theo đúng công thức phân tách chênh lệch trong lý thuyết nội suy song tuyến tính:
    delta = f_l1k1 + f_lk - f_l1k - f_lk1
    f_prime = f_lk + a * (f_l1k - f_lk) + b * (f_lk1 - f_lk) + a * b * delta

    return f_prime


# ==============================================================================
# 4. ÁNH XẠ THUẬN (CÓ LỖ TRỐNG) & ÁNH XẠ NGƯỢC (BACKWARD MAPPING)
# ==============================================================================

def forward_mapping(
    image: np.ndarray, matrix_3x3: np.ndarray, output_shape: tuple = None
) -> np.ndarray:
    """
    Minh họa Ánh xạ thuận (Forward Mapping):
    Duyệt từng điểm (x, y) trên ảnh gốc, tính (x', y') = T(x, y) rồi gán lên ảnh đích.
    Khi phóng to hoặc xoay ảnh, nhiều tọa độ (x', y') trên ảnh đích không được điểm nào
    ánh xạ tới, gây ra hiện tượng lỗ trống (gaps / holes).
    """
    rows, cols = image.shape[:2]
    if output_shape is None:
        out_rows, out_cols = rows, cols
    else:
        out_rows, out_cols = output_shape

    result = np.zeros((out_rows, out_cols), dtype=np.uint8)

    a11, a12, a13 = matrix_3x3[0, 0], matrix_3x3[0, 1], matrix_3x3[0, 2]
    a21, a22, a23 = matrix_3x3[1, 0], matrix_3x3[1, 1], matrix_3x3[1, 2]

    for y in range(rows):
        for x in range(cols):
            # Tính tọa độ đích (x', y') từ (x, y)
            x_prime = int(round(a11 * x + a12 * y + a13))
            y_prime = int(round(a21 * x + a22 * y + a23))
            if 0 <= y_prime < out_rows and 0 <= x_prime < out_cols:
                result[y_prime, x_prime] = image[y, x]

    return result


def affine_backward_mapping(
    image: np.ndarray,
    matrix_3x3: np.ndarray,
    output_shape: tuple = None,
    interpolation: str = "bilinear",
) -> np.ndarray:
    """
    2.2. Ánh xạ ngược (Backward Mapping) kết hợp Nội suy mức xám:
    Để tránh hiện tượng lỗ trống (gaps) trên ảnh kết quả g(x', y'), ta duyệt qua từng
    tọa độ nguyên (x', y') trên ảnh kết quả, tìm tọa độ thực tương ứng trên ảnh gốc:
        (x, y) = T^{-1}(x', y')
    Sau đó tính giá trị mức xám bằng nội suy Nearest Neighbor hoặc Bilinear.

    Tham số:
        image: Ảnh đa mức xám đầu vào (2D uint8).
        matrix_3x3: Ma trận biến đổi Affine thuận 3x3.
        output_shape: Kích thước ảnh đầu ra (out_rows, out_cols). Mặc định giữ nguyên kích thước.
        interpolation: 'nearest' (Láng giềng gần nhất) hoặc 'bilinear' (Song tuyến tính).
    """
    rows, cols = image.shape[:2]
    if output_shape is None:
        out_rows, out_cols = rows, cols
    else:
        out_rows, out_cols = output_shape

    # Bước 1: Kiểm tra điều kiện Jacobian != 0 và tìm ma trận ánh xạ ngược T^{-1}
    _, inv_matrix = compute_jacobian_and_inverse(matrix_3x3)
    inv_11, inv_12, inv_13 = inv_matrix[0, 0], inv_matrix[0, 1], inv_matrix[0, 2]
    inv_21, inv_22, inv_23 = inv_matrix[1, 0], inv_matrix[1, 1], inv_matrix[1, 2]

    result = np.zeros((out_rows, out_cols), dtype=np.uint8)
    use_bilinear = interpolation.lower() == "bilinear"

    # Bước 2: Duyệt từng điểm ảnh đích (x_prime, y_prime)
    for y_prime in range(out_rows):
        for x_prime in range(out_cols):
            # Ánh xạ ngược về tọa độ thực (x, y) trên không gian ảnh gốc
            x = inv_11 * x_prime + inv_12 * y_prime + inv_13
            y = inv_21 * x_prime + inv_22 * y_prime + inv_23

            # Bước 3: Nội suy mức xám tại tọa độ thực (x, y)
            if use_bilinear:
                val = interpolate_bilinear(image, x, y)
            else:
                val = interpolate_nearest(image, x, y)

            # Làm tròn và giới hạn trong [0, 255]
            ival = int(round(val))
            if ival < 0:
                ival = 0
            elif ival > 255:
                ival = 255
            result[y_prime, x_prime] = ival

    return result


# ==============================================================================
# CÁC HÀM ĐỐI CHIẾU TƯƠNG ỨNG SỬ DỤNG THƯ VIỆN CHUẨN OPENCV
# ==============================================================================

def opencv_affine_transform(
    image: np.ndarray,
    matrix_3x3: np.ndarray,
    output_shape: tuple = None,
    interpolation: str = "bilinear",
) -> np.ndarray:
    """
    Thực hiện biến đổi Affine bằng hàm có sẵn `cv2.warpAffine` của OpenCV.
    Lấy 2 hàng đầu của ma trận 3x3 làm ma trận 2x3 cho cv2.warpAffine.
    """
    rows, cols = image.shape[:2]
    if output_shape is None:
        out_rows, out_cols = rows, cols
    else:
        out_rows, out_cols = output_shape

    matrix_2x3 = matrix_3x3[:2, :].astype(np.float64)
    flag = cv2.INTER_LINEAR if interpolation.lower() == "bilinear" else cv2.INTER_NEAREST

    return cv2.warpAffine(
        image,
        matrix_2x3,
        (out_cols, out_rows),
        flags=flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

