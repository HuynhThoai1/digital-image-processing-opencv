# Tổng Hợp Kết Quả Thực Nghiệm & So Sánh Với OpenCV

## 1. Bảng So Sánh Chất Lượng và Hiệu Năng Thực Thi

| Nhóm | Thuật toán | T_Custom (ms) | T_OpenCV (ms) | Tỷ lệ (Custom/CV2) | MSE | PSNR (dB) | SSIM | Ghi chú đối chiếu |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1. Màu sắc | BGR to Grayscale | 15.014 | 0.148 | 101.7x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.cvtColor |
| 1. Màu sắc | Linear (a=1.25, b=25) | 7.632 | 0.321 | 23.8x | 0.3400 | 52.82 | 1.0000 | vs cv2.addWeighted |
| 1. Màu sắc | Contrast Stretching | 10.544 | 0.044 | 240.7x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.normalize |
| 1. Màu sắc | Logarithm Transform | 11.026 | 1.695 | 6.5x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.LUT (Log) |
| 1. Màu sắc | Gamma (gamma=0.5) | 7.727 | 1.525 | 5.1x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.LUT (Gamma) |
| 1. Màu sắc | Histogram Equalization | 6.571 | 0.032 | 204.1x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.equalizeHist |
| 2. Hình học | Affine Nearest Neighbor | 72.089 | 3.049 | 23.6x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.warpAffine (NEAREST) |
| 2. Hình học | Affine Bilinear Interp | 74.839 | 0.350 | 213.8x | 27.6855 | 33.71 | 0.9937 | vs cv2.warpAffine (LINEAR) |
| 3. Làm trơn | 3.1 Box Filter (3x3) | 92.915 | 0.198 | 469.0x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.blur |
| 3. Làm trơn | 3.2 Gaussian Filter (3x3) | 114.935 | 0.493 | 233.0x | 0.0278 | 63.69 | 1.0000 | vs cv2.GaussianBlur |
| 3. Làm trơn | 3.3 Median Filter (3x3) | 89.545 | 0.084 | 1067.3x | 0.8571 | 48.80 | 0.9998 | vs cv2.medianBlur |
| 3. Làm trơn | 3.4 Constrained Averaging | 104.531 | N/A | N/A | 8.9694 | 38.60 | 0.9978 | vs Clean Image (Salt&Pepper) |
| 3. Làm trơn | 3.5 Gradient-Weighted | 159.940 | N/A | N/A | 220.4734 | 24.70 | 0.9489 | vs Clean Image (Gaussian Noise) |
| 3. Làm trơn | 3.6 Rotated Mask (8 masks) | 632.380 | N/A | N/A | 166.2176 | 25.92 | 0.9607 | vs Clean Image (Gaussian Noise) |
| 3. Làm trơn | 3.7 MMSE Filter (3x3) | 124.002 | N/A | N/A | 102.1942 | 28.04 | 0.9753 | vs Clean Image (Gaussian Noise) |
| 4. Biên cạnh | 4.1 Prewitt (k=1) | 188.571 | 0.434 | 434.6x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.filter2D |
| 4. Biên cạnh | 4.2 Sobel (k=2) | 214.257 | 0.385 | 556.2x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.Sobel |
| 4. Biên cạnh | 4.3 Frei-Chen (k=sqrt(2)) | 187.206 | 0.270 | 693.6x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.filter2D |
| 4. Biên cạnh | 4.4 Roberts (2x2) | 105.040 | 0.203 | 517.7x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.filter2D |
| 4. Biên cạnh | 4.5 Laplace (3x3) | 89.767 | 0.224 | 400.4x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.Laplacian |
| 4. Biên cạnh | 4.6 LoG (Mexican Hat) | 222.378 | 0.444 | 501.0x | 0.0000 | Inf (Exact) | 1.0000 | vs cv2.filter2D (LoG) |
| 4. Biên cạnh | 4.7 Canny (5-Step) | 455.027 | 0.837 | 543.8x | 127.1600 | 27.09 | 0.9892 | vs cv2.Canny |

## 2. Bảng Tự Đánh Giá Mức Độ Hoàn Thành (0 - 100%)

| STT | Hạng mục yêu cầu | Chi tiết cài đặt | Mức độ hoàn thành |
|---:|---|---|---:|
| 1 | Biến đổi màu (Color Transformation) | Tuyến tính mức xám, Co giãn tương phản (Contrast Stretching), Phi tuyến Log, Lũy thừa Gamma, Cân bằng lược đồ xám 5 bước (Histogram Equalization) | **100%** |
| 2 | Biến đổi hình học (Geometric Transformation) | Biến đổi Affine (Tịnh tiến, Thu phóng, Xoay, Trượt), Kiểm tra Jacobian, Ánh xạ thuận (minh họa lỗ trống) & Ánh xạ ngược (Backward Mapping) với nội suy Nearest Neighbor và Bilinear | **100%** |
| 3 | Làm trơn ảnh (Image Smoothing - Đủ 7 thuật toán) | Box Filter, Gaussian Filter, Median Filter, Constrained Averaging Filter, Gradient-weighted Filter, Rotated Mask Filter, MMSE Filter | **100%** |
| 4 | Phát hiện biên cạnh (Edge Detection - Đủ các toán tử) | Toán tử Gradient bậc 1 (Prewitt, Sobel, Frei-Chen, Roberts), Đạo hàm bậc 2 (Laplace, LoG Mexican Hat), Phương pháp Canny đầy đủ 5 bước | **100%** |
| 5 | So sánh & Đánh giá với OpenCV | So sánh trực quan bằng ảnh ghép lưới, đánh giá định lượng MSE/PSNR/SSIM và thời gian thực thi (Runtime Benchmark) | **100%** |
