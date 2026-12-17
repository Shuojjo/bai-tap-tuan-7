# Bài Tập Tuần 7 - Giới Thiệu Trí Tuệ Nhân Tạo

## Thông tin sinh viên
- **Họ và tên:** Phạm Vũ Hải
- **Mã sinh viên:** 26022825
- **Lớp:** AI4
- **Chủ đề:** Buổi 8 — AI hoạt động như thế nào? Từ hệ chuyên gia đến học máy và học sâu

---

## Cấu trúc thư mục
```text
.
├── code/
│   ├── 01_linreg.py
│   ├── 02_gradient_descent.py
│   ├── 03_logistic.py
│   ├── 04_knn_scratch.py
│   ├── 05_tree.py
│   ├── 06_kmeans_scratch.py
│   ├── 07_qlearning.py
│   ├── 08_perceptron.py
│   ├── 09_forward_backward.py
│   ├── 10_mlp_scratch.py
│   ├── 11_moons.py
│   ├── 12_digits.py
│   ├── 13_conv.py
│   └── 14_regularization.py
├── data/
│   ├── diem_thi.csv
│   ├── iris.csv
│   └── khach_hang.csv
├── Bao_cao_Bai_tap_Tuan_7_Pham_Vu_Hai.pptx
├── gen_data.py
├── iris_knn_mlp.py
└── README.md
```

---

## Nội dung thực hành (Slide 83 & Slide 85)

| Tệp | Mô tả | Dữ liệu | Kết quả chạy thực tế |
| :--- | :--- | :--- | :--- |
| `code/01_linreg.py` | Hồi quy tuyến tính (2 đặc trưng: giờ học, số buổi vắng) | `diem_thi.csv` | RMSE = `0.73`, R² = `0.89`, dự đoán = `6.64` |
| `code/02_gradient_descent.py` | Hồi quy tuyến tính bằng hạ gradient | `diem_thi.csv` | MSE giảm `31.866` → `0.589`, `w = 0.873`, `b = 0.947` |
| `code/03_logistic.py` | Hồi quy logistic dự đoán xác suất đậu | `diem_thi.csv` | Accuracy = `0.867` |
| `code/04_knn_scratch.py` | Cài đặt k-NN từ đầu bằng NumPy | `iris.csv` | Accuracy (k=5) = `0.978` |
| `code/05_tree.py` | Cây quyết định (độ sâu 3) và xuất luật NẾU–THÌ | `iris.csv` | Accuracy = `0.933` |
| `code/06_kmeans_scratch.py` | Phân cụm k-means (k=3) từ đầu bằng NumPy | `khach_hang.csv` | Hội tụ sau `6` vòng lặp, kích thước cụm `[60, 40, 50]` |
| `code/07_qlearning.py` | Học tăng cường Q-learning trên lưới 4×4 | — | Tìm được chính sách tối ưu tránh bẫy về đích |
| `code/08_perceptron.py` | Perceptron trên bảng chân trị AND, OR, XOR | — | AND/OR: `1.00`, XOR: `0.50` |
| `code/09_forward_backward.py` | Lan truyền tới và lan truyền ngược mạng 2–2–1 | — | `p = 0.542`, `L = 0.21` |
| `code/10_mlp_scratch.py` | Mạng nơ-ron 2–4–1 giải bài toán XOR | — | Loss giảm `0.2749` → `0.0006` |
| `code/11_moons.py` | So sánh Logistic, k-NN, Cây quyết định, MLP | `make_moons` | k-NN test = `0.950`, MLP test = `0.942` |
| `code/12_digits.py` | MLP `(64, 32)` nhận dạng chữ số viết tay | `digits` | Train = `1.0`, Test = `0.976` |
| `code/13_conv.py` | Phép tích chập với bộ lọc Sobel dọc | `digits` | Ảnh `(8, 8)` → bản đồ đặc trưng `(6, 6)` |
| `code/14_regularization.py` | Điều chuẩn mạng nơ-ron `(100, 100)` | `make_moons` | Weight decay test = `0.858` |
| `iris_knn_mlp.py` | Demo phân loại hoa Iris: so sánh k-NN và MLP | `load_iris` | k-NN gốc test = `0.978`, MLP test = `0.956`; 5-fold CV: k-NN `0.960 ± 0.025`, MLP `0.967 ± 0.030` |

---

## Yêu cầu môi trường & Hướng dẫn chạy

### 1. Cài đặt thư viện
```bash
pip install numpy pandas scikit-learn matplotlib
```

### 2. Chạy mã nguồn
Chạy từ thư mục gốc của dự án để đường dẫn `data/...` hoạt động đúng:
```bash
python code/01_linreg.py
python code/02_gradient_descent.py
# ... tương tự cho các file còn lại trong code/
python iris_knn_mlp.py
```

---

## Trả lời câu hỏi thảo luận & chuẩn bị (Slide 83–84)

### 1. Khi nào nên dùng Hệ chuyên gia thay vì Học máy?
- **Tri thức rõ ràng, ổn định, phạm vi hẹp:** Luật `NẾU–THÌ` có thể được chuyên gia phát biểu tường minh và ít thay đổi (ví dụ: tư vấn thuế, kiểm tra quy chuẩn, chẩn đoán lỗi thiết bị).
- **Thiếu hụt dữ liệu gán nhãn:** Khi chưa có đủ dữ liệu lịch sử để mô hình học máy tự rút quy luật.
- **Yêu cầu khả năng giải thích cao:** Những lĩnh vực cần truy vết rõ luật nào dẫn tới kết luận (y tế, pháp lý, tài chính).

### 2. Vì sao Học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?
- **Cần rất nhiều dữ liệu:** Mạng học sâu có hàng triệu đến hàng tỷ tham số cần học; ít dữ liệu sẽ dễ quá khớp (*overfitting*) và khó tự học biểu diễn đặc trưng tốt từ dữ liệu thô (ảnh, tiếng nói, văn bản).
- **Cần năng lực tính toán lớn:** Huấn luyện lặp qua nhiều epoch với hàng loạt phép nhân ma trận trong lan truyền tới và lan truyền ngược, đòi hỏi phần cứng xử lý song song như **GPU/TPU**.

### 3. So sánh độ chính xác `k-NN` và `MLP` trên tập Iris (`iris_knn_mlp.py`)
- Trên lát cắt train/test `70/30` (`random_state=42`):
  - `k-NN (k=5, dữ liệu gốc)` đạt **Test Accuracy = `0.978`** (44/45, nhầm 1 mẫu `virginica` sang `versicolor`).
  - `k-NN (k=5, đã chuẩn hóa)` đạt **Test Accuracy = `0.911`** (41/45, do chuẩn hóa làm tăng trọng số nhiễu của đặc trưng đài hoa trên lát cắt này).
  - `MLP (16, 8) (đã chuẩn hóa)` đạt **Test Accuracy = `0.956`** (43/45, nhầm 2 mẫu `virginica` sang `versicolor`).
- Trên **kiểm tra chéo 5 phần (5-fold CV)** kết hợp `StandardScaler` trong `Pipeline`:
  - `k-NN (k=5)`: **`0.960 ± 0.025`**
  - `MLP (16, 8)`: **`0.967 ± 0.030`**
- **Nhận xét:** Với dữ liệu nhỏ và sạch như Iris (150 mẫu, 4 đặc trưng số), `k-NN` cho hiệu quả rất cao mà không cần huấn luyện phức tạp; khi đánh giá ổn định trên 5 fold, `MLP` cho độ chính xác trung bình nhỉnh hơn nhưng cần bước chuẩn hóa và huấn luyện lặp.

### 4. Chuẩn bị buổi sau: Phần cứng dùng cho AI (CPU, GPU, TPU)
- **CPU:** Ít nhân mạnh, tối ưu xử lý tuần tự và logic rẽ nhánh; phù hợp hệ chuyên gia, tiền xử lý dữ liệu và học máy cơ bản.
- **GPU:** Hàng nghìn nhân song song, tối ưu nhân ma trận/vector; là phần cứng chủ lực cho huấn luyện và suy luận mạng nơ-ron/học sâu.
- **TPU:** Vi mạch chuyên dụng (ASIC) do Google thiết kế riêng cho phép toán tensor mật độ lớn, tối ưu thông lượng và hiệu quả năng lượng cho học sâu quy mô lớn.
