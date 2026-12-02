# -*- coding: utf-8 -*-
"""
Package chứa các module xử lý ảnh số cơ bản 

Bao gồm 4 nhóm thuật toán chính:
1. color_transform: Biến đổi màu (Tuyến tính, Co giãn tương phản, Log, Gamma, Cân bằng Histogram)
2. geometric_transform: Biến đổi hình học (Affine, Ánh xạ ngược, Nội suy Nearest Neighbor & Bilinear)
3. smoothing: Làm trơn ảnh (Đầy đủ 7 thuật toán lý thuyết: Box, Gaussian, Median, Constrained Averaging,
              Gradient-weighted, Rotated Mask, MMSE)
4. edge_detection: Phát hiện biên cạnh (Đầy đủ các toán tử: Prewitt, Sobel, Frei-Chen, Roberts,
                   Laplace, LoG - Mexican Hat, Canny 5 bước)
"""

from . import color_transform
from . import geometric_transform
from . import smoothing
from . import edge_detection
from . import evaluation
from . import utils

__all__ = [
    "color_transform",
    "geometric_transform",
    "smoothing",
    "edge_detection",
    "evaluation",
    "utils",
]

