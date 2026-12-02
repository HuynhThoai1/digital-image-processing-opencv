# Báo Cáo Đồ Án #01: Xử Lý Ảnh Số Cơ Bản Với Thư Viện OpenCV

- **Môn học:** Xử lý ảnh số & Video số
- **Bộ môn:** Thị giác Máy tính & Điều khiển học Thông minh - FIT HCMUS
- **Giảng viên hướng dẫn:** TS. Lý Quốc Ngọc
- **Sinh viên thực hiện:** Huỳnh Chí Thoại (MSSV: 24120457)

---

## Cấu Trúc Thư Mục Báo Cáo (`report/`)

```text
report/
├── main.tex                 # File LaTeX chính (Root file)
├── references.bib           # Danh mục trích dẫn tài liệu tham khảo (BibTeX)
├── frontmatter/             # Các trang mở đầu
│   ├── titlepage.tex        # Trang bìa chính thức
│   ├── lorg.tex             # Bản cam kết học thuật
│   └── thuat_ngu.tex        # Bảng thuật ngữ chuyên ngành và từ viết tắt
├── chapters/                # Nội dung các chương của báo cáo
│   ├── 01-mo-dau.tex        # Giới thiệu mục tiêu & Bảng tự đánh giá (0-100%)
│   ├── 02-bien-doi-mau.tex  # Nhóm 1: Biến đổi màu & Cân bằng lược đồ xám 5 bước
│   ├── 03-bien-doi-hinh-hoc.tex # Nhóm 2: Biến đổi hình học Affine, Jacobian, Ánh xạ ngược & Nội suy
│   ├── 04-lam-tron-anh.tex  # Nhóm 3: Đầy đủ 7 thuật toán làm trơn ảnh
│   ├── 05-phat-hien-bien-canh.tex # Nhóm 4: Đầy đủ toán tử biên cạnh bậc 1, bậc 2 & Canny 5 bước
│   ├── 06-danh-gia-hieu-nang.tex # Bảng Benchmark tổng hợp & Phân tích chuyên sâu hiệu năng
│   └── 07-ket-luan.tex      # Tổng kết, bài học kinh nghiệm & Hướng phát triển
├── images/
│   ├── logos/               # Logo trường HCMUS
│   └── figures/             # 9 hình ảnh đối sánh thực nghiệm xuất từ product
└── setup/                   # Cấu hình định dạng và gói lệnh
    ├── packages.tex         # Khai báo các gói lệnh
    └── macros.tex           # Cấu hình heading, bảng biểu, khoảng cách
```

---

## Hướng Dẫn Biên Dịch Báo Cáo

### Cách 1: Sử dụng Overleaf
1. Nén toàn bộ thư mục `report/` thành file `.zip`.
2. Truy cập [Overleaf](https://www.overleaf.com), bấm **New Project** $\to$ **Upload Project** và tải file `.zip` lên.
3. Trong phần **Menu** (góc trên bên trái Overleaf):
   - Chọn **Compiler:** `XeLaTeX` (hoặc `pdfLaTeX`).
   - Chọn **Main document:** `main.tex`.
4. Bấm **Recompile** để xem và tải về file PDF.

### Cách 2: Biên dịch trên máy tính cá nhân (VS Code / TeXstudio / MiKTeX / TeX Live)
- Mở file `report/main.tex`.
- Chọn trình biên dịch **XeLaTeX** để hỗ trợ đầy đủ font chữ Unicode tiếng Việt Times New Roman.
- Nhấn tổ hợp phím biên dịch (hoặc chạy lệnh: `xelatex main.tex && bibtex main && xelatex main.tex && xelatex main.tex`).
