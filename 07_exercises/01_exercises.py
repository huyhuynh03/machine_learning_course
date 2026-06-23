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
        # 🏋️ Bài tập tổng hợp — Machine Learning End-to-End

        ## 📋 Hướng dẫn
        Đây là bài tập tổng hợp kiến thức từ **toàn bộ khoá học**. Mỗi bài yêu cầu bạn
        áp dụng nhiều kỹ năng: EDA, tiền xử lý, chọn mô hình, đánh giá, tune.

        **Quy tắc**:
        - Thay phần `# TODO` bằng code của bạn.
        - Mỗi bài có gợi ý ở cuối (ẩn trong cell riêng).
        - Cố gắng tự làm trước khi xem gợi ý!

        ---

        ## 🎯 Bài 1 — Phân loại Titanic (End-to-End)

        **Yêu cầu**: Xây pipeline hoàn chỉnh đạt accuracy ≥ 80% trên test set.

        Các bước:
        1. Load dữ liệu Titanic.
        2. EDA: phân phối, tương quan, NaN.
        3. Feature Engineering: tạo ít nhất 2 feature mới.
        4. Pipeline: ColumnTransformer + mô hình.
        5. So sánh ít nhất 3 mô hình bằng CV.
        6. Tune mô hình tốt nhất.
        7. Đánh giá trên test: confusion matrix + classification report.
        """
    )
    return


@app.cell
def __(np, pd):
    # ===== BÀI 1: Load dữ liệu =====
    URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    try:
        titanic = pd.read_csv(URL)
    except Exception:
        rng = np.random.default_rng(0)
        n = 891
        titanic = pd.DataFrame({
            "Survived": rng.integers(0, 2, n),
            "Pclass":   rng.integers(1, 4, n),
            "Sex":      rng.choice(["male", "female"], n),
            "Age":      rng.normal(30, 12, n).clip(1, 80),
            "SibSp":    rng.integers(0, 5, n),
            "Parch":    rng.integers(0, 4, n),
            "Fare":     rng.exponential(30, n),
            "Embarked": rng.choice(["S", "C", "Q", None], n),
            "Name":     [f"Person_{i}" for i in range(n)],
        })
    print("Shape:", titanic.shape)
    titanic.head()
    return (titanic,)


@app.cell
def __(titanic):
    # TODO: EDA — khám phá dữ liệu
    # 1. In .info(), .describe()
    # 2. Đếm NaN
    # 3. Vẽ ít nhất 2 biểu đồ (survival rate theo Sex, Pclass...)
    print(titanic.info())
    print("\nNaN:")
    print(titanic.isna().sum())
    return


@app.cell
def __(titanic):
    # TODO: Feature Engineering
    # Gợi ý: FamilySize, IsAlone, Title (trích từ Name), AgeGroup, FareBin
    df = titanic.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    # Thêm feature của bạn ở đây...
    df.head()
    return (df,)


@app.cell
def __(df):
    # TODO: Xây Pipeline + ColumnTransformer + So sánh mô hình
    # Gợi ý:
    # from sklearn.compose import ColumnTransformer
    # from sklearn.pipeline import Pipeline
    # from sklearn.model_selection import cross_val_score, GridSearchCV
    # from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    # from sklearn.linear_model import LogisticRegression
    pass
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🎯 Bài 2 — Dự đoán giá nhà (Regression)

        **Yêu cầu**: Đạt R² ≥ 0.75 trên California Housing.

        Các bước:
        1. Load California Housing.
        2. EDA: phân phối target, correlation heatmap.
        3. Thử ít nhất 4 mô hình: LinearRegression, Ridge, RF, XGBoost.
        4. Dùng Pipeline + StandardScaler.
        5. Cross-validation với RMSE và R².
        6. Tune mô hình tốt nhất.
        7. Vẽ Predicted vs Actual.
        """
    )
    return


@app.cell
def __():
    # ===== BÀI 2: Load dữ liệu =====
    from sklearn.datasets import fetch_california_housing
    cal = fetch_california_housing(as_frame=True)
    print("Shape:", cal.data.shape)
    print("Target:", cal.target.describe())
    cal.data.head()
    return cal, fetch_california_housing


@app.cell
def __(cal):
    # TODO: EDA
    # 1. Histogram của target (giá nhà)
    # 2. Correlation heatmap
    # 3. Scatter: MedInc vs target
    pass
    return


@app.cell
def __(cal):
    # TODO: So sánh mô hình bằng CV
    # Gợi ý:
    # from sklearn.linear_model import LinearRegression, Ridge
    # from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    # scoring = "neg_root_mean_squared_error"
    pass
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🎯 Bài 3 — Phân cụm khách hàng (Unsupervised)

        **Yêu cầu**: Tìm số cụm tối ưu và mô tả đặc điểm từng cụm.

        Các bước:
        1. Tạo/load dữ liệu khách hàng (hoặc dùng `make_blobs`).
        2. StandardScaler.
        3. Elbow method + Silhouette score → chọn K.
        4. Fit KMeans.
        5. PCA 2D → vẽ scatter tô màu theo cụm.
        6. Mô tả từng cụm (mean của mỗi feature).
        """
    )
    return


@app.cell
def __(np, pd):
    # ===== BÀI 3: Tạo dữ liệu khách hàng =====
    rng3 = np.random.default_rng(42)
    n = 500
    df_cust = pd.DataFrame({
        "Age":            rng3.integers(18, 70, n),
        "AnnualIncome":   rng3.exponential(50, n) * 1000,
        "SpendingScore":  rng3.integers(1, 100, n),
        "NumPurchases":   rng3.poisson(10, n),
        "AvgOrderValue":  rng3.exponential(50, n),
    })
    print(df_cust.describe().round(1))
    return df_cust, n, rng3


@app.cell
def __(df_cust):
    # TODO: Clustering pipeline
    # 1. StandardScaler
    # 2. Elbow + Silhouette
    # 3. KMeans fit
    # 4. PCA 2D + scatter
    # 5. groupby("Cluster").mean()
    pass
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🎯 Bài 4 — Phân loại chữ số viết tay (Multi-class)

        **Yêu cầu**: Đạt accuracy ≥ 97% trên digits.

        Các bước:
        1. Load digits (1797 ảnh 8×8).
        2. Hiển thị vài ảnh mẫu.
        3. So sánh: KNN, SVM-RBF, RandomForest, MLP.
        4. Tune mô hình tốt nhất.
        5. In confusion matrix — số nào hay bị nhầm?
        6. (Bonus) Dùng PCA giảm chiều trước, so sánh tốc độ.
        """
    )
    return


@app.cell
def __():
    # ===== BÀI 4: Load digits =====
    from sklearn.datasets import load_digits
    digits = load_digits()
    print("Shape:", digits.data.shape)
    print("Classes:", digits.target_names)
    return digits, load_digits


@app.cell
def __(digits):
    # TODO: Hiển thị ảnh mẫu + so sánh mô hình
    pass
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🎯 Bài 5 — Phân loại văn bản (NLP cơ bản)

        **Yêu cầu**: Phân loại 4 chủ đề tin tức, accuracy ≥ 85%.

        Các bước:
        1. Load 20 newsgroups (4 categories).
        2. Pipeline: TfidfVectorizer → mô hình.
        3. So sánh: MultinomialNB, LogisticRegression, LinearSVC.
        4. Tune `TfidfVectorizer` params (min_df, max_df, ngram_range).
        5. In top 10 từ đặc trưng mỗi class.
        """
    )
    return


@app.cell
def __():
    # ===== BÀI 5: Load text data =====
    from sklearn.datasets import fetch_20newsgroups
    cats = ["sci.space", "rec.sport.hockey", "comp.graphics", "talk.politics.misc"]
    try:
        train_text = fetch_20newsgroups(subset="train", categories=cats,
                                        remove=("headers", "footers", "quotes"))
        test_text = fetch_20newsgroups(subset="test", categories=cats,
                                       remove=("headers", "footers", "quotes"))
        print(f"Train: {len(train_text.data)} | Test: {len(test_text.data)}")
        print("Categories:", train_text.target_names)
        text_loaded = True
    except Exception as e:
        print("Không tải được:", e)
        text_loaded = False
    return cats, fetch_20newsgroups, test_text, text_loaded, train_text


@app.cell
def __(text_loaded):
    # TODO: Pipeline TF-IDF + mô hình
    if text_loaded:
        pass  # code ở đây
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🎯 Bài 6 — Mini Kaggle: Dự đoán bệnh tim

        **Yêu cầu**: Xây mô hình end-to-end, tối ưu F1-score.

        Dataset: Heart Disease UCI (có sẵn trong sklearn hoặc tải từ URL).

        Các bước:
        1. Load & EDA.
        2. Xử lý NaN, encoding.
        3. Pipeline hoàn chỉnh.
        4. So sánh ≥ 4 mô hình.
        5. Tune bằng RandomizedSearchCV.
        6. Đánh giá: ROC-AUC, F1, Precision, Recall.
        7. Vẽ ROC curve.
        """
    )
    return


@app.cell
def __(np, pd):
    # ===== BÀI 6: Tạo dữ liệu Heart Disease giả lập =====
    rng6 = np.random.default_rng(42)
    n6 = 303
    heart = pd.DataFrame({
        "age":      rng6.integers(29, 77, n6),
        "sex":      rng6.integers(0, 2, n6),
        "cp":       rng6.integers(0, 4, n6),
        "trestbps": rng6.integers(94, 200, n6),
        "chol":     rng6.integers(126, 564, n6),
        "fbs":      rng6.integers(0, 2, n6),
        "restecg":  rng6.integers(0, 3, n6),
        "thalach":  rng6.integers(71, 202, n6),
        "exang":    rng6.integers(0, 2, n6),
        "oldpeak":  rng6.uniform(0, 6.2, n6).round(1),
        "slope":    rng6.integers(0, 3, n6),
        "ca":       rng6.integers(0, 5, n6),
        "thal":     rng6.integers(0, 4, n6),
        "target":   rng6.integers(0, 2, n6),
    })
    print("Shape:", heart.shape)
    print("Target distribution:")
    print(heart["target"].value_counts())
    heart.head()
    return heart, n6, rng6


@app.cell
def __(heart):
    # TODO: EDA + Pipeline + Tune + Evaluate
    pass
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 💡 Gợi ý chung cho tất cả bài tập

        ### Quy trình chuẩn:
        ```python
        # 1. Import
        from sklearn.pipeline import Pipeline
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        from sklearn.impute import SimpleImputer
        from sklearn.model_selection import cross_val_score, GridSearchCV

        # 2. Xác định cột
        num_cols = [...]
        cat_cols = [...]

        # 3. Preprocessor
        preprocessor = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant")),
                              ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ])

        # 4. Full pipeline
        pipe = Pipeline([("prep", preprocessor), ("clf", SomeModel())])

        # 5. CV
        scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")

        # 6. Tune
        grid = GridSearchCV(pipe, param_grid, cv=5, scoring="accuracy")
        grid.fit(X_train, y_train)
        ```

        ### Checklist trước khi nộp:
        - [ ] Đã xử lý NaN?
        - [ ] Đã scale dữ liệu (nếu cần)?
        - [ ] Đã dùng Pipeline (tránh leakage)?
        - [ ] Đã dùng CV (không chỉ 1 lần split)?
        - [ ] Đã thử ≥ 3 mô hình?
        - [ ] Đã tune hyperparameter?
        - [ ] Đã vẽ confusion matrix / ROC?
        """
    )
    return


if __name__ == "__main__":
    app.run()
