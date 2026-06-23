# 🎓 Khóa học Machine Learning từ Cơ bản đến Nâng cao

Khóa học sử dụng **Marimo notebook** (thay thế Jupyter) với Python. Mỗi bài đều có **lý thuyết + code thực hành + bài tập**.

---

## 📋 Mục lục

### 🔰 Phần 0 — Prerequisites: Thư viện Python cần học TRƯỚC khi vào ML

> Đây là phần **bắt buộc**. Bạn không thể học ML tốt nếu chưa nắm vững các thư viện này.

| Thứ tự | Thư viện | Vai trò | Notebook |
|--------|----------|---------|----------|
| 1 | **NumPy** | Tính toán mảng/ma trận, nền tảng của mọi thư viện ML | [`00_prerequisites/01_numpy.py`](00_prerequisites/01_numpy.py) |
| 2 | **Pandas** | Xử lý dữ liệu dạng bảng (CSV, Excel...) | [`00_prerequisites/02_pandas.py`](00_prerequisites/02_pandas.py) |
| 3 | **Matplotlib + Seaborn** | Trực quan hoá dữ liệu | [`00_prerequisites/03_visualization.py`](00_prerequisites/03_visualization.py) |
| 4 | **Scikit-learn** | Thư viện ML chính (sẽ dùng xuyên suốt từ phần 1) | dùng trong các phần sau |

**Mức độ ưu tiên học các thư viện**:
1. ⭐⭐⭐ **NumPy** — không thể bỏ qua, mọi thứ trong ML đều là vector/matrix.
2. ⭐⭐⭐ **Pandas** — 80% công việc của data scientist là làm sạch dữ liệu.
3. ⭐⭐ **Matplotlib / Seaborn** — để hiểu dữ liệu trước khi mô hình hoá.
4. ⭐⭐⭐ **Scikit-learn** — API thống nhất `fit()` / `predict()` / `transform()`.
5. ⭐ **SciPy** — học khi gặp tối ưu hoá / thống kê nâng cao.
6. ⭐ **Statsmodels** — học khi cần mô hình thống kê (hồi quy có p-value).
7. (Sau cùng) **TensorFlow / PyTorch** — khi sang Deep Learning.

---

### 📘 Phần 1 — Giới thiệu Machine Learning

- [`01_introduction/01_what_is_ml.py`](01_introduction/01_what_is_ml.py) — ML là gì, các loại học máy, quy trình ML chuẩn.

### 📗 Phần 2 — Học có giám sát (Supervised Learning)

| # | Chủ đề | Notebook |
|---|--------|----------|
| 1 | Linear Regression — Hồi quy tuyến tính | [`02_supervised/01_linear_regression.py`](02_supervised/01_linear_regression.py) |
| 2 | Logistic Regression — Phân loại nhị phân | [`02_supervised/02_logistic_regression.py`](02_supervised/02_logistic_regression.py) |
| 3 | KNN — K láng giềng gần nhất | [`02_supervised/03_knn.py`](02_supervised/03_knn.py) |
| 4 | Decision Tree & Random Forest | [`02_supervised/04_tree_and_forest.py`](02_supervised/04_tree_and_forest.py) |
| 5 | Support Vector Machine | [`02_supervised/05_svm.py`](02_supervised/05_svm.py) |
| 6 | Naive Bayes | [`02_supervised/06_naive_bayes.py`](02_supervised/06_naive_bayes.py) |

### 📙 Phần 3 — Học không giám sát (Unsupervised Learning)

| # | Chủ đề | Notebook |
|---|--------|----------|
| 1 | K-Means Clustering | [`03_unsupervised/01_kmeans.py`](03_unsupervised/01_kmeans.py) |
| 2 | PCA — Giảm chiều dữ liệu | [`03_unsupervised/02_pca.py`](03_unsupervised/02_pca.py) |

### 📕 Phần 4 — Đánh giá & tinh chỉnh mô hình

| # | Chủ đề | Notebook |
|---|--------|----------|
| 1 | Cross-Validation & Metrics | [`04_evaluation/01_cross_validation.py`](04_evaluation/01_cross_validation.py) |
| 2 | Hyperparameter Tuning (GridSearch, RandomSearch) | [`04_evaluation/02_hyperparameter_tuning.py`](04_evaluation/02_hyperparameter_tuning.py) |

### 📔 Phần 5 — Nâng cao

| # | Chủ đề | Notebook |
|---|--------|----------|
| 1 | Pipeline & Feature Engineering | [`05_advanced/01_pipeline_feature_engineering.py`](05_advanced/01_pipeline_feature_engineering.py) |
| 2 | Ensemble & XGBoost | [`05_advanced/02_ensemble_xgboost.py`](05_advanced/02_ensemble_xgboost.py) |

### 🤖 Phần 6 — Bước đầu vào Deep Learning

- [`06_neural_networks/01_intro_neural_network.py`](06_neural_networks/01_intro_neural_network.py)

### 🏋️ Phần 7 — Bài tập tổng hợp

- [`07_exercises/`](07_exercises/) — bài tập kèm gợi ý lời giải.

---

## ⚙️ Cài đặt môi trường

Có **2 cách** để chạy khóa học. Chọn 1 trong 2 tùy bạn thích.

### 🐳 Cách 1 — Docker (khuyên dùng, chạy là được, không cần cài Python)

Cách này đảm bảo môi trường **giống hệt nhau trên mọi máy** (Windows / macOS / Linux). Bạn chỉ cần cài [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
# Clone repo về
git clone <link-repo-cua-ban>
cd Machine_learning

# Build và chạy (lần đầu sẽ tải thư viện, hơi lâu)
docker compose up --build
```

Sau khi chạy, mở trình duyệt tại **http://localhost:2718** là vào được Marimo. Mọi thay đổi trong notebook sẽ được lưu thẳng ra thư mục dự án trên máy bạn.

Để tắt: nhấn `Ctrl + C` trong terminal, hoặc chạy `docker compose down`.

### 🐍 Cách 2 — Môi trường ảo Python (venv)

Yêu cầu **Python 3.12**. Các phiên bản thư viện đã được pin cố định trong [`requirements.txt`](requirements.txt) để tránh lệch phiên bản giữa các máy.

```bash
# Tạo môi trường ảo (khuyến khích)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# Cài đặt thư viện
pip install -r requirements.txt
```

## ▶️ Chạy notebook Marimo

Mỗi file `.py` trong khoá học **chính là một notebook Marimo**. Có 2 cách chạy:

```bash
# 1) Chế độ chỉnh sửa (giống Jupyter, tương tác được)
marimo edit 00_prerequisites/01_numpy.py

# 2) Chế độ chạy như app (chỉ xem kết quả)
marimo run 00_prerequisites/01_numpy.py
```

> 💡 **Khác biệt với Jupyter**: Marimo notebook là file `.py` thuần Python, dễ commit Git, tự động chạy lại các cell phụ thuộc khi giá trị thay đổi (reactive), không có vấn đề "hidden state" như Jupyter.

---

## 🗺️ Lộ trình học đề xuất (8–12 tuần)

| Tuần | Nội dung |
|------|----------|
| 1–2  | NumPy + Pandas + Visualization |
| 3    | Phần 1: Khái niệm ML + Phần 2.1 Linear Regression |
| 4    | Phần 2.2 Logistic + 2.3 KNN |
| 5    | Phần 2.4 Tree/Forest + 2.5 SVM |
| 6    | Phần 2.6 Naive Bayes + Phần 3 Unsupervised |
| 7    | Phần 4 Evaluation + Hyperparameter Tuning |
| 8    | Phần 5 Pipeline + XGBoost |
| 9–10 | Phần 6 Neural Network |
| 11–12| Làm bài tập tổng hợp ở Phần 7 |

---

## 📚 Tài liệu tham khảo

- **Sách**: *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* — Aurélien Géron.
- **Khoá học**: Andrew Ng — Machine Learning (Coursera).
- **Tiếng Việt**: [machinelearningcoban.com](https://machinelearningcoban.com) — Vũ Hữu Tiệp.
- **Docs chính thức**: [scikit-learn.org](https://scikit-learn.org), [numpy.org](https://numpy.org), [pandas.pydata.org](https://pandas.pydata.org).
