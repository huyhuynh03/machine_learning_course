import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def __():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid")
    return mo, np, pd, plt, sns


@app.cell
def __(mo):
    mo.md(
        r"""
        # 📘 Phần 1 — Giới thiệu Machine Learning

        ## 🎯 Mục tiêu
        - Hiểu **Machine Learning là gì** và khi nào nên dùng.
        - Phân biệt **3 loại học máy**: Supervised / Unsupervised / Reinforcement.
        - Nắm **quy trình ML chuẩn** gồm 7 bước.
        - Tự tay chạy mô hình ML đầu tiên với scikit-learn.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Machine Learning là gì?

        **Định nghĩa kinh điển (Tom Mitchell, 1997):**
        > Một chương trình máy tính được gọi là *học* từ kinh nghiệm **E** đối với một loại nhiệm vụ **T**
        > và độ đo hiệu năng **P** nếu hiệu năng của nó trên **T**, đo bằng **P**, cải thiện theo **E**.

        Ví dụ với bộ lọc spam email:
        - **T**: phân loại email là spam hay không.
        - **E**: hàng triệu email đã được người dùng đánh dấu spam.
        - **P**: tỷ lệ phân loại đúng (accuracy).

        **Khác biệt với lập trình truyền thống:**

        | Truyền thống | Machine Learning |
        |---|---|
        | Lập trình viên viết **luật** | Máy tự **học luật** từ dữ liệu |
        | Input + Luật → Output | Input + Output → **Luật** |
        | Phù hợp khi luật rõ ràng | Phù hợp khi luật phức tạp / mơ hồ |

        **Khi nào nên dùng ML?**
        - Vấn đề có quá nhiều quy tắc, viết tay không xuể (lọc spam, dịch máy).
        - Môi trường thay đổi liên tục, cần hệ thống tự thích nghi.
        - Có lượng lớn dữ liệu lịch sử.
        - Cần khám phá pattern ẩn trong dữ liệu.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Ba loại học máy

        ### 🟦 Supervised Learning (Học có giám sát)
        Dữ liệu có **nhãn** (label). Mô hình học ánh xạ `X → y`.

        - **Regression** (hồi quy): `y` là số liên tục. Vd: dự đoán giá nhà.
        - **Classification** (phân loại): `y` là nhãn rời rạc. Vd: spam / không spam.

        ### 🟧 Unsupervised Learning (Học không giám sát)
        Dữ liệu **không có nhãn**. Mô hình tự tìm cấu trúc.

        - **Clustering** (phân cụm): nhóm khách hàng tương tự.
        - **Dimensionality Reduction** (giảm chiều): nén đặc trưng.
        - **Anomaly Detection**: phát hiện bất thường.

        ### 🟥 Reinforcement Learning (Học tăng cường)
        Một **agent** tương tác với **môi trường** và học qua phần thưởng.
        Vd: AlphaGo, xe tự lái, robot.

        ---
        ### Ngoài ra còn có:
        - **Semi-supervised**: ít nhãn + nhiều dữ liệu không nhãn.
        - **Self-supervised**: tự tạo nhãn từ dữ liệu (nền tảng của LLM hiện đại).
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 3️⃣ Một số khái niệm bắt buộc phải nhớ

        | Thuật ngữ | Ý nghĩa |
        |---|---|
        | **Feature** (đặc trưng) | Biến đầu vào, ký hiệu `X`. Một bản ghi có nhiều feature. |
        | **Target / Label** | Biến đầu ra cần dự đoán, ký hiệu `y`. |
        | **Sample / Instance** | Một dòng dữ liệu (1 ví dụ). |
        | **Training set** | Dùng để **huấn luyện** mô hình. |
        | **Test set** | Dùng để **đánh giá** mô hình (dữ liệu mô hình chưa từng thấy). |
        | **Validation set** | Tập trung gian, dùng để chọn hyperparameter. |
        | **Overfitting** | Mô hình thuộc lòng training, kém trên test. |
        | **Underfitting** | Mô hình quá đơn giản, kém cả training lẫn test. |
        | **Bias / Variance** | Hai nguồn lỗi cốt lõi của mô hình. |

        ### Bias–Variance trade-off (đánh đổi cốt lõi)
        - **High bias** → underfitting (mô hình quá đơn giản).
        - **High variance** → overfitting (mô hình quá phức tạp, nhạy với nhiễu).
        - Mục tiêu: cân bằng cả hai.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Quy trình ML chuẩn (7 bước)

        ```
        1. Hiểu bài toán       → mục tiêu kinh doanh, metric thành công
        2. Thu thập dữ liệu    → CSV, DB, API, scraping...
        3. EDA                 → khám phá, vẽ biểu đồ, phát hiện vấn đề
        4. Tiền xử lý          → xử lý NaN, encoding, scaling, feature engineering
        5. Chọn & huấn luyện   → thử nhiều mô hình baseline
        6. Đánh giá             → cross-validation, metrics phù hợp
        7. Triển khai & giám sát → đưa lên production, theo dõi data drift
        ```

        ⚠️ **Bí quyết**: 80% thời gian thật ra dành cho **bước 2–4**, không phải mô hình.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Mô hình ML đầu tiên — End-to-end

        Chúng ta sẽ dùng tập **Iris** kinh điển: phân loại 3 loài hoa diên vĩ
        dựa trên 4 đặc trưng (chiều dài/rộng đài hoa, cánh hoa).
        """
    )
    return


@app.cell
def __():
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    return (
        KNeighborsClassifier,
        accuracy_score,
        classification_report,
        confusion_matrix,
        load_iris,
        train_test_split,
    )


@app.cell
def __(load_iris, pd):
    # Bước 2: Load dữ liệu
    iris = load_iris(as_frame=True)
    X = iris.data           # DataFrame 4 cột
    y = iris.target         # Series: 0, 1, 2
    target_names = iris.target_names

    df_iris = pd.concat([X, y.rename("species")], axis=1)
    df_iris["species_name"] = df_iris["species"].map(dict(enumerate(target_names)))
    print("Shape:", df_iris.shape)
    df_iris.head()
    return X, df_iris, iris, target_names, y


@app.cell
def __(df_iris):
    # Bước 3: EDA cơ bản
    print(df_iris.describe().round(2))
    print("\nPhân phối nhãn:")
    print(df_iris["species_name"].value_counts())
    return


@app.cell
def __(df_iris, sns):
    # Pairplot — nhìn nhanh khả năng tách nhóm
    g = sns.pairplot(
        df_iris.drop(columns="species"),
        hue="species_name", height=2, corner=True, diag_kind="kde",
    )
    g.fig.suptitle("Iris — pairplot", y=1.02)
    g.fig
    return (g,)


@app.cell
def __(X, train_test_split, y):
    # Bước 4-5: Tách train/test rồi huấn luyện
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    print("Train:", X_train.shape, "| Test:", X_test.shape)
    return X_test, X_train, y_test, y_train


@app.cell
def __(KNeighborsClassifier, X_train, y_train):
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)
    print("Đã huấn luyện:", model)
    return (model,)


@app.cell
def __(
    X_test,
    accuracy_score,
    classification_report,
    confusion_matrix,
    model,
    target_names,
    y_test,
):
    # Bước 6: Đánh giá
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return (y_pred,)


@app.cell
def __(confusion_matrix, plt, sns, target_names, y_pred, y_test):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=target_names, yticklabels=target_names, ax=ax,
    )
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title("Confusion Matrix")
    fig
    return ax, cm, fig


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Phân tích kết quả

        - **Accuracy ~96–100%** trên Iris là điều bình thường — đây là dataset rất "ngoan".
        - Trong thực tế bạn sẽ phải làm việc với accuracy 70–85% và phải tinh chỉnh nhiều.
        - **Confusion matrix** quan trọng hơn accuracy: cho biết mô hình hay nhầm lớp nào với lớp nào.

        ### API thống nhất của scikit-learn
        Mọi mô hình đều theo mẫu:
        ```python
        model = SomeModel(...)
        model.fit(X_train, y_train)         # huấn luyện
        y_pred = model.predict(X_test)      # dự đoán
        # Có thể có thêm:
        proba  = model.predict_proba(X_test)  # phân loại
        score  = model.score(X_test, y_test)  # độ chính xác mặc định
        ```
        Điều này cực kỳ tiện: đổi `KNeighborsClassifier` thành `LogisticRegression`,
        `RandomForestClassifier`... mà không phải sửa code phía sau.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        ### Bài 1
        Thay `n_neighbors` của KNN bằng `1, 3, 7, 15`. Quan sát accuracy thay đổi thế nào?
        Bạn nhận ra điều gì?

        ### Bài 2
        Đổi tỷ lệ test thành `0.4`. So sánh accuracy. Tỷ lệ test lớn hơn có chắc tốt hơn không?

        ### Bài 3
        Thay `KNeighborsClassifier` bằng `LogisticRegression` (`max_iter=200`).
        Đánh giá. Kết luận: với dataset này, mô hình nào tốt hơn?

        ### Bài 4 (thử thách)
        Dùng dataset `wine` (`from sklearn.datasets import load_wine`):
        chạy KNN và in classification_report. Đây là bài toán phân loại 3 lớp khác.
        """
    )
    return


@app.cell
def __(KNeighborsClassifier, X_test, X_train, y_test, y_train):
    # ========== BÀI 1 ==========
    print("k | accuracy")
    for k in [1, 3, 5, 7, 15]:
        m = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        print(f"{k:2d} | {m.score(X_test, y_test):.4f}")
    return (k,)


@app.cell
def __(KNeighborsClassifier, X, train_test_split, y):
    # ========== BÀI 2 ==========
    for ts in [0.2, 0.3, 0.4]:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=ts, random_state=42, stratify=y
        )
        acc = KNeighborsClassifier().fit(Xtr, ytr).score(Xte, yte)
        print(f"test_size={ts} → acc={acc:.4f} (test có {len(yte)} mẫu)")
    return Xte, Xtr, acc, ts, yte, ytr


@app.cell
def __(
    X_test,
    X_train,
    accuracy_score,
    target_names,
    y_test,
    y_train,
):
    # ========== BÀI 3 ==========
    from sklearn.linear_model import LogisticRegression
    logreg = LogisticRegression(max_iter=200).fit(X_train, y_train)
    y_pred_lr = logreg.predict(X_test)
    print(f"LogReg accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
    print("Lớp dự đoán theo target:", target_names)
    return LogisticRegression, logreg, y_pred_lr


@app.cell
def __(KNeighborsClassifier, classification_report, train_test_split):
    # ========== BÀI 4 ==========
    from sklearn.datasets import load_wine
    wine = load_wine(as_frame=True)
    Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(
        wine.data, wine.target, test_size=0.2,
        random_state=42, stratify=wine.target,
    )
    knn_w = KNeighborsClassifier(n_neighbors=5).fit(Xw_tr, yw_tr)
    print(classification_report(
        yw_te, knn_w.predict(Xw_te),
        target_names=wine.target_names,
    ))
    return Xw_te, Xw_tr, knn_w, load_wine, wine, yw_te, yw_tr


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - ML = học từ dữ liệu, khác lập trình thủ công.
        - 3 loại chính: supervised, unsupervised, reinforcement.
        - Quy trình 7 bước, trong đó **EDA + tiền xử lý** chiếm 80% công sức.
        - API scikit-learn: `fit / predict / score` — quen mẫu này là làm được mọi mô hình.
        - Bước tiếp theo: học từng thuật toán cụ thể, bắt đầu với **Linear Regression**.
        """
    )
    return


if __name__ == "__main__":
    app.run()
