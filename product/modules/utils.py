# -*- coding: utf-8 -*-
"""
Module tiện ích (utils.py):
- Đọc/ghi ảnh và chuyển đổi không gian màu cơ bản phục vụ hiển thị.
- Chuẩn bị bộ ảnh mẫu thử nghiệm trong `sample_images/` hoàn toàn độc lập:
  từ ảnh gốc `Lenna.jpg` có sẵn trong `sample_images/` (hoặc tự sinh ảnh tổng hợp
  nếu không tìm thấy file), tự động tạo ảnh đa mức xám, ảnh độ tương phản thấp,
  ảnh nhiễu muối tiêu (Salt & Pepper) và ảnh nhiễu Gaussian.
- Ghép lưới ảnh so sánh (Side-by-side comparison grid) có tiêu đề trực quan bằng OpenCV.
"""

import os
import cv2
import numpy as np


def ensure_dir(directory_path: str) -> None:
    """Tạo thư mục nếu chưa tồn tại."""
    if directory_path and not os.path.exists(directory_path):
        os.makedirs(directory_path, exist_ok=True)


def load_grayscale(image_path: str) -> np.ndarray:
    """
    Đọc ảnh mức xám (Grayscale) từ đường dẫn.
    Trả về mảng numpy 2D kiểu uint8 có giá trị trong đoạn [0, 255].
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Không thể đọc file ảnh tại: {image_path}")
    return img


def load_color(image_path: str) -> np.ndarray:
    """
    Đọc ảnh màu BGR từ đường dẫn bằng OpenCV.
    """
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Không thể đọc file ảnh tại: {image_path}")
    return img


def add_salt_and_pepper_noise(
    image: np.ndarray, salt_prob: float = 0.03, pepper_prob: float = 0.03, seed: int = 42
) -> np.ndarray:
    """
    Thêm nhiễu muối tiêu (Salt-and-Pepper Noise) vào ảnh mức xám để kiểm thử
    hiệu quả của bộ lọc Trung vị (Median Filter) và Trung bình có ràng buộc.

    - Nhiễu muối (Salt): điểm ảnh bị đẩy lên cực đại 255 với xác suất salt_prob.
    - Nhiễu tiêu (Pepper): điểm ảnh bị kéo xuống cực tiểu 0 với xác suất pepper_prob.
    """
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    random_matrix = rng.random(image.shape[:2])

    # Gán mức xám 255 cho các điểm nhiễu muối
    noisy[random_matrix < salt_prob] = 255
    # Gán mức xám 0 cho các điểm nhiễu tiêu
    noisy[(random_matrix >= salt_prob) & (random_matrix < salt_prob + pepper_prob)] = 0
    return noisy


def add_gaussian_noise(
    image: np.ndarray, mean: float = 0.0, sigma: float = 20.0, seed: int = 42
) -> np.ndarray:
    """
    Thêm nhiễu trắng cộng tính phân bố chuẩn (Additive White Gaussian Noise - AWGN)
    với kỳ vọng `mean` và độ lệch chuẩn `sigma` (phương sai nhiễu = sigma^2).
    Phục vụ kiểm thử bộ lọc Gaussian, Rotated Mask và đặc biệt là MMSE Filter.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(mean, sigma, image.shape).astype(np.float64)
    noisy = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    return noisy


def generate_synthetic_test_image(size: int = 150) -> np.ndarray:
    """
    Tạo ảnh mẫu tổng hợp gồm các khối hình học (hình tròn, hình chữ nhật, đa giác,
    dải chuyển sắc mượt) dùng làm phương án dự phòng nếu thư mục sample_images trống.
    """
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            img[y, x] = [int(40 + 80 * x / size), int(40 + 80 * y / size), 60]

    cv2.rectangle(img, (20, 20), (75, 75), (220, 200, 180), -1)
    cv2.circle(img, (110, 50), 28, (80, 180, 240), -1)
    pts = np.array([[30, 130], [75, 90], [125, 135]], np.int32)
    cv2.fillPoly(img, [pts], (180, 240, 120))
    return img


def prepare_sample_images(sample_dir: str) -> dict:
    """
    Chuẩn bị đầy đủ các ảnh thử nghiệm bên trong thư mục `sample_dir` (mặc định là `sample_images/`).
    Hoàn toàn độc lập, không phụ thuộc bất kỳ thư mục bên ngoài nào:
    - Nếu `Lenna.jpg` đã có sẵn trong `sample_images/`, đọc trực tiếp ảnh này.
    - Từ ảnh gốc, tự động sinh các biến thể kiểm thử (Grayscale, Low-Contrast, Salt-and-Pepper,
      Gaussian Noise) nếu chưa tồn tại.
    """
    ensure_dir(sample_dir)
    paths = {}

    lenna_color_path = os.path.join(sample_dir, "Lenna.jpg")
    lenna_color = None
    if os.path.exists(lenna_color_path):
        lenna_color = cv2.imread(lenna_color_path, cv2.IMREAD_COLOR)

    # Nếu vì lý do nào đó file Lenna.jpg bị xóa, tự sinh ảnh mẫu tổng hợp để chương trình luôn chạy được
    if lenna_color is None:
        lenna_color = generate_synthetic_test_image(size=150)
        cv2.imwrite(lenna_color_path, lenna_color)

    paths["color"] = lenna_color_path

    # 1. Ảnh đa mức xám Lenna_gray.png
    lenna_gray_path = os.path.join(sample_dir, "Lenna_gray.png")
    lenna_gray = cv2.cvtColor(lenna_color, cv2.COLOR_BGR2GRAY)
    if not os.path.exists(lenna_gray_path):
        cv2.imwrite(lenna_gray_path, lenna_gray)
    paths["gray"] = lenna_gray_path

    # 2. Ảnh có độ tương phản thấp (dải mức xám bị co hẹp trong [60, 140])
    low_contrast_path = os.path.join(sample_dir, "Lenna_low_contrast.png")
    if not os.path.exists(low_contrast_path):
        low_contrast = np.clip(
            (lenna_gray.astype(np.float64) / 255.0) * 80.0 + 60.0, 0, 255
        ).astype(np.uint8)
        cv2.imwrite(low_contrast_path, low_contrast)
    paths["low_contrast"] = low_contrast_path

    # 3. Ảnh nhiễu muối tiêu (Salt & Pepper)
    sp_path = os.path.join(sample_dir, "Lenna_salt_pepper.png")
    if not os.path.exists(sp_path):
        sp_noisy = add_salt_and_pepper_noise(lenna_gray, salt_prob=0.04, pepper_prob=0.04)
        cv2.imwrite(sp_path, sp_noisy)
    paths["salt_pepper"] = sp_path

    # 4. Ảnh nhiễu Gaussian (sigma = 20)
    gauss_path = os.path.join(sample_dir, "Lenna_gaussian_noise.png")
    if not os.path.exists(gauss_path):
        gauss_noisy = add_gaussian_noise(lenna_gray, mean=0.0, sigma=20.0)
        cv2.imwrite(gauss_path, gauss_noisy)
    paths["gaussian_noise"] = gauss_path

    return paths


def create_comparison_grid(
    images: list,
    titles: list,
    cols: int = 3,
    cell_size: tuple = (220, 220),
    header_height: int = 36,
) -> np.ndarray:
    """
    Ghép danh sách các ảnh thành một lưới ảnh (Grid) có tiêu đề phía trên mỗi ảnh.
    Hàm sử dụng trực tiếp các hàm vẽ của OpenCV để hiển thị trực quan hoặc lưu thành file PNG.
    """
    n = len(images)
    if n == 0:
        raise ValueError("Danh sách ảnh truyền vào create_comparison_grid đang rỗng.")

    rows = (n + cols - 1) // cols
    cell_w, cell_h = cell_size
    pad = 12

    total_h = rows * (cell_h + header_height + pad) + pad
    total_w = cols * (cell_w + pad) + pad

    canvas = np.full((total_h, total_w, 3), 248, dtype=np.uint8)

    for idx, (img, title) in enumerate(zip(images, titles)):
        r = idx // cols
        c = idx % cols

        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + header_height + pad)

        if img.ndim == 2:
            img_vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img_vis = img.copy()

        img_resized = cv2.resize(img_vis, (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)

        # Vẽ khung nền tiêu đề
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + header_height), (35, 55, 85), -1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.44
        thickness = 1
        text_size, _ = cv2.getTextSize(title, font, font_scale, thickness)
        text_x = x0 + max(4, (cell_w - text_size[0]) // 2)
        text_y = y0 + (header_height + text_size[1]) // 2
        cv2.putText(
            canvas,
            title,
            (text_x, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

        img_y0 = y0 + header_height
        canvas[img_y0 : img_y0 + cell_h, x0 : x0 + cell_w] = img_resized
        cv2.rectangle(
            canvas,
            (x0, y0),
            (x0 + cell_w, img_y0 + cell_h),
            (160, 170, 185),
            1,
        )

    return canvas
