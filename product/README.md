# Bài Tập Thực Hành #01: Xử Lý Ảnh Số Cơ Bản Với Thư Viện OpenCV

- **Môn học:** Xử lý ảnh số & Video số 
- **Khoa:** Công nghệ Thông tin - Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM 
- **Giảng viên hướng dẫn:** Thầy Lý Quốc Ngọc và Thầy Nguyễn Mạnh Hùng

---

## 1. Cấu Trúc Thư Mục Mã Nguồn (`product/`)

```text
product/
├── main.py                        # Chương trình chính chạy toàn bộ thí nghiệm & benchmark
├── demo.ipynb                     # Jupyter Notebook tương tác minh họa từng thuật toán
├── requirements.txt               # Các thư viện Python cần thiết (numpy, opencv-python)
├── README.md                      # Tài liệu hướng dẫn sử dụng & Bảng tự đánh giá
├── modules/                       # Package chứa toàn bộ cài đặt thủ công (from-scratch)
│   ├── __init__.py
│   ├── color_transform.py         # Nhóm 1: Biến đổi màu (Tuyến tính, Co giãn, Log, Gamma, HistEqual 5 bước)
│   ├── geometric_transform.py     # Nhóm 2: Biến đổi hình học (Affine, Jacobian, Backward Mapping, Nearest & Bilinear)
│   ├── smoothing.py               # Nhóm 3: Làm trơn ảnh (Đủ 7 thuật toán lý thuyết)
│   ├── edge_detection.py          # Nhóm 4: Phát hiện biên cạnh (Prewitt, Sobel, Frei-Chen, Roberts, Laplace, LoG, Canny 5 bước)
│   ├── evaluation.py              # Đo lường MSE, PSNR, SSIM, Runtime & Xuất bảng LaTeX
│   └── utils.py                   # Đọc/ghi ảnh, tạo nhiễu, ghép lưới ảnh so sánh
├── sample_images/                 # Bộ ảnh mẫu tự động trích xuất & khởi tạo
└── results/                       # Kết quả đầu ra phục vụ báo cáo Overleaf
    ├── figures/                   # 9 hình ghép lưới đối sánh chất lượng cao (.png)
    ├── benchmark_summary.md       # Bảng tổng hợp kết quả định dạng Markdown
    ├── benchmark_table.tex        # Bảng so sánh chất lượng & hiệu năng định dạng LaTeX
    └── self_evaluation_table.tex  # Bảng tự đánh giá mức độ hoàn thành (0-100%) định dạng LaTeX
```

---

## 2. Danh Mục Đầy Đủ Các Thuật Toán Đã Cài Đặt Thủ Công

### Nhóm 1: Phép Biến Đổi Màu (`modules/color_transform.py`)
1. **Chuyển đổi ảnh màu BGR sang Đa mức xám:** $Y = 0.299R + 0.587G + 0.114B$.
2. **Biến đổi tuyến tính mức xám:** $g(x,y) = a \cdot f(x,y) + b$.
3. **Biến đổi co giãn dải mức xám (Contrast Stretching):** $g(x,y) = \frac{g_2 - g_1}{f_2 - f_1}(f(x,y) - f_1) + g_1$.
4. **Biến đổi phi tuyến Logarithm:** $g(x,y) = c \cdot \log(1 + |f(x,y)|)$ với $c = \frac{255}{\log(1 + \max(f))}$.
5. **Biến đổi phi tuyến Lũy thừa (Gamma Correction):** $g(x,y) = c \cdot [f(x,y)]^\gamma$.
6. **Cân bằng lược đồ xám (Histogram Equalization):** Cài đặt đúng quy trình 5 bước (Khởi tạo mảng $H \to$ Đếm tần suất $H[f(x,y)] \to$ Tính tích lũy $T \to$ Chuẩn hóa $T$ về $[0, 255] \to$ Ánh xạ $g(x,y) = T[f(x,y)]$).

### Nhóm 2: Phép Biến Đổi Hình Học (`modules/geometric_transform.py`)
1. **Biến đổi Affine tổng quát $3 \times 3$:** Tịnh tiến (Translation), Thu phóng (Scaling), Xoay quanh tâm (Rotation), Biến dạng trượt (Shearing).
2. **Điều kiện khả nghịch Jacobian:** Tính định thức $J = a_{11}a_{22} - a_{12}a_{21} \neq 0$ và tìm ma trận nghịch đảo $T^{-1}$.
3. **Ánh xạ thuận (Forward Mapping) & Ánh xạ ngược (Backward Mapping):** Minh họa trực quan hiện tượng lỗ trống (gaps) khi ánh xạ thuận và khắc phục hoàn toàn bằng ánh xạ ngược $(x,y) = T^{-1}(x',y')$.
4. **Nội suy mức xám (2 phương pháp):**
   - Nội suy láng giềng gần nhất (*Nearest Neighbor*): $f'(x',y') = f(\text{round}(x), \text{round}(y))$.
   - Nội suy song tuyến tính (*Bilinear Interpolation*): $f'(x',y') = f(l,k) + a[f(l+1,k)-f(l,k)] + b[f(l,k+1)-f(l,k)] + ab\Delta$.

### Nhóm 3: Thuật Toán Làm Trơn Ảnh (`modules/smoothing.py`) — Đầy đủ 7 thuật toán
1. **Toán tử Trung bình (Box Filter):** Mặt nạ đều $h = \frac{1}{9}\mathbf{1}_{3\times 3}$.
2. **Toán tử Gaussian (Gaussian Filter):** Mặt nạ phân bố chuẩn 2D $h(i,j) = \frac{1}{2\pi\sigma^2}e^{-\frac{i^2+j^2}{2\sigma^2}}$.
3. **Toán tử Trung vị (Median Filter):** Sắp xếp vùng lân cận $I_1 \le I_2 \le \dots \le I_n$ và lấy phần tử trung vị $I_{\nu+1}$.
4. **Toán tử Trung bình có Ràng buộc (Constrained Averaging Filter):** Lọc trung bình có điều kiện đối với các điểm nhiễu nằm ngoài dải mức xám $[\min, \max]$ cho phép.
5. **Toán tử Trung bình có Trọng số Gradient (Gradient-weighted Filter):** Trọng số nghịch đảo với độ chênh lệch mức xám $\delta(i,j) = \frac{1}{|f(m,n)-f(i,j)|+\epsilon}$, bảo toàn biên cạnh.
6. **Toán tử Trung bình dựa trên Mặt nạ Quay (Rotated Mask Filter):** Khảo sát 8 mặt nạ $3 \times 3$ xoay quanh điểm ảnh, chọn mặt nạ $R_{\min}$ có phương sai $\sigma_k^2$ nhỏ nhất.
7. **Toán tử Sai số Bình phương Trung bình Tối tiểu (MMSE Filter):** Lọc thích nghi dựa trên tỷ số giữa phương sai nhiễu $\sigma_\eta^2$ và phương sai cục bộ $\sigma_f^2$.

### Nhóm 4: Thuật Toán Phát Hiện Biên Cạnh (`modules/edge_detection.py`) — Đầy đủ các toán tử
1. **Toán tử Gradient bậc 1 ($3 \times 3$ và $2 \times 2$):**
   - **Prewitt** ($k = 1$)
   - **Sobel** ($k = 2$)
   - **Frei-Chen** ($k = \sqrt{2}$)
   - **Roberts** ($2 \times 2$)
2. **Toán tử Đạo hàm bậc 2:**
   - **Laplace** ($3 \times 3$)
   - **Laplace of Gaussian - LoG** (Hạt nhân *Mexican Hat*)
3. **Phương pháp Canny (Đầy đủ 5 bước):**
   - Bước 1: Làm mịn Gaussian $\to$ Bước 2: Tính biên độ & hướng Sobel $\to$ Bước 3: Nén phi cực đại (NMS) $\to$ Bước 4: Phân ngưỡng kép ($T_{\text{low}}, T_{\text{high}}$) $\to$ Bước 5: Theo vết liên thông (Edge Tracking).

---

## 3. Hướng Dẫn Chạy Chương Trình

```bash
# Cài đặt thư viện (nếu chưa có)
pip install -r requirements.txt

# Chạy toàn bộ 4 nhóm thuật toán, sinh ảnh kết quả và bảng LaTeX
python main.py --group all --repeats 3

# Hoặc chạy riêng từng nhóm thuật toán
python main.py --group color
python main.py --group geometric
python main.py --group smoothing
python main.py --group edge
```

---

## 4. Bảng Tự Đánh Giá Mức Độ Hoàn Thành (0 - 100%)

| STT | Nội dung yêu cầu | Chi tiết thực hiện | Mức độ hoàn thành |
|:---:|---|---|:---:|
| 1 | Biến đổi màu (*Color transformation*) | Tuyến tính, Co giãn tương phản, Logarithm, Gamma, Cân bằng lược đồ xám 5 bước | **100%** |
| 2 | Biến đổi hình học (*Geometric transformation*) | Affine (Tịnh tiến, Thu phóng, Xoay, Trượt), Jacobian, Ánh xạ ngược, Nội suy Nearest & Bilinear | **100%** |
| 3 | Thuật toán làm trơn ảnh (*Image smoothing*) | Đầy đủ 7 thuật toán: Box, Gaussian, Median, Constrained Averaging, Gradient-weighted, Rotated Mask, MMSE | **100%** |
| 4 | Thuật toán phát hiện biên cạnh (*Edge detection*) | Đầy đủ các toán tử: Prewitt, Sobel, Frei-Chen, Roberts, Laplace, LoG (Mexican Hat), Canny 5 bước | **100%** |
| 5 | So sánh kết quả & hiệu năng với OpenCV | Đánh giá định lượng (MSE, PSNR, SSIM, Runtime) và trực quan hóa đầy đủ | **100%** |

