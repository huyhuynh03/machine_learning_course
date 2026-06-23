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
        # 📕 Bài 4.2 — Hyperparameter Tuning

        ## 🎯 Mục tiêu
        - Phân biệt **parameter** (mô hình tự học) vs **hyperparameter** (ta chọn).
        - Nắm 3 chiến lược tìm kiếm: **GridSearch**, **RandomSearch**, **Bayesian**.
        - Biết cách kết hợp tuning với Pipeline để tránh data leakage.
        - Hiểu **nested CV** — đánh giá mô hình đã tuning một cách không thiên lệch.

        ## 📐 Hyperparameter là gì?
        - **Parameter**: trọng số mô hình tự học từ dữ liệu (vd: `coef_` của LinearRegression).
        - **Hyperparameter**: ta phải chọn **trước** khi train (vd: `C` của SVM, `max_depth` của cây).

        Chọn sai hyperparameter → overfit hoặc underfit. Tuning = tìm bộ tham số tốt nhất.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ GridSearchCV — duyệt toàn bộ lưới

        Thử **mọi tổ hợp** trong lưới tham số, đánh giá bằng CV.

        - Ưu: đảm bảo tìm được tốt nhất trong lưới.
        - Nhược: **chậm** khi lưới lớn. Nếu có 4 tham số × 5 giá trị = 625 tổ hợp × 5 fold = 3125 lần fit.
        """
    )
    return


@app.cell
def __():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import (
        GridSearchCV, RandomizedSearchCV,
        StratifiedKFold, cross_val_score,
    )
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return (
        GridSearchCV,
        Pipeline,
        RandomForestClassifier,
        RandomizedSearchCV,
        SVC,
        StandardScaler,
        StratifiedKFold,
        cross_val_score,
        load_breast_cancer,
    )


@app.cell
def __(GridSearchCV, Pipeline, SVC, StandardScaler, load_breast_cancer):
    data = load_breast_cancer()
    X, y = data.data, data.target

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC()),
    ])

    param_grid = {
        "svm__C":      [0.01, 0.1, 1, 10, 100],
        "svm__gamma":  ["scale", 0.001, 0.01, 0.1],
        "svm__kernel": ["rbf", "linear"],
    }

    grid = GridSearchCV(
        pipe, param_grid,
        cv=5, scoring="accuracy",
        n_jobs=-1, verbose=0,
        return_train_score=True,
    )
    grid.fit(X, y)

    print(f"Best params: {grid.best_params_}")
    print(f"Best CV acc: {grid.best_score_:.4f}")
    print(f"Tổng số tổ hợp: {len(grid.cv_results_['mean_test_score'])}")
    return X, data, grid, param_grid, pipe, y


@app.cell
def __(grid, pd):
    # Xem top 10 tổ hợp
    df_grid = pd.DataFrame(grid.cv_results_)
    top10 = (
        df_grid[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        .sort_values("rank_test_score")
        .head(10)
    )
    top10
    return df_grid, top10


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ RandomizedSearchCV — hiệu quả hơn

        Thay vì duyệt toàn bộ, **lấy mẫu ngẫu nhiên** `n_iter` tổ hợp từ không gian tham số.

        - Ưu: nhanh hơn nhiều, đặc biệt khi không gian lớn.
        - Nhược: không đảm bảo tìm được tốt nhất, nhưng thực tế thường **đủ tốt**.
        - Có thể dùng **phân phối liên tục** (uniform, loguniform) thay vì danh sách rời rạc.
        """
    )
    return


@app.cell
def __(
    Pipeline,
    RandomForestClassifier,
    RandomizedSearchCV,
    X,
    np,
    y,
):
    from scipy.stats import randint, uniform

    pipe_rf = Pipeline([
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])

    param_dist = {
        "clf__n_estimators":  randint(50, 500),
        "clf__max_depth":     [None, 5, 10, 20, 30],
        "clf__min_samples_split": randint(2, 20),
        "clf__min_samples_leaf":  randint(1, 10),
        "clf__max_features":  ["sqrt", "log2", None],
    }

    random_search = RandomizedSearchCV(
        pipe_rf, param_dist,
        n_iter=50,  # chỉ thử 50 tổ hợp
        cv=5, scoring="accuracy",
        random_state=42, n_jobs=-1,
    )
    random_search.fit(X, y)

    print(f"Best params: {random_search.best_params_}")
    print(f"Best CV acc: {random_search.best_score_:.4f}")
    return param_dist, pipe_rf, randint, random_search, uniform


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 3️⃣ So sánh Grid vs Random

        | Tiêu chí | GridSearch | RandomSearch |
        |---|---|---|
        | Đảm bảo tối ưu | ✅ (trong lưới) | ❌ |
        | Tốc độ | 🐢 Chậm | ⚡ Nhanh |
        | Không gian liên tục | ❌ | ✅ |
        | Khi nào dùng | Ít tham số, lưới nhỏ | Nhiều tham số, khám phá |

        ### Chiến lược thực tế:
        1. **RandomSearch** trước (n_iter=50–100) để khám phá vùng tốt.
        2. **GridSearch** sau trên vùng hẹp đã tìm được.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Bayesian Optimization (nâng cao)

        Thay vì random, dùng **mô hình xác suất** (Gaussian Process) để dự đoán
        vùng nào có khả năng cho kết quả tốt → thử ở đó.

        Thư viện phổ biến:
        - `scikit-optimize` (`BayesSearchCV`)
        - `Optuna`
        - `Hyperopt`

        Ưu: hiệu quả nhất khi mỗi lần fit rất tốn (deep learning).
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 5️⃣ Tuning trong Pipeline — tránh data leakage")
    return


@app.cell
def __(GridSearchCV, Pipeline, SVC, StandardScaler, X, y):
    from sklearn.decomposition import PCA

    # Pipeline phức tạp: Scale → PCA → SVM
    pipe_full = Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA()),
        ("svm",    SVC()),
    ])

    # Tune cả số PCs lẫn tham số SVM
    param_grid_full = {
        "pca__n_components": [5, 10, 20, 30],
        "svm__C":            [0.1, 1, 10],
        "svm__gamma":        ["scale", 0.01, 0.1],
    }

    grid_full = GridSearchCV(
        pipe_full, param_grid_full,
        cv=5, scoring="accuracy", n_jobs=-1,
    )
    grid_full.fit(X, y)
    print(f"Best: {grid_full.best_params_}")
    print(f"Best CV: {grid_full.best_score_:.4f}")
    return PCA, grid_full, param_grid_full, pipe_full


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Nested Cross-Validation — đánh giá không thiên lệch

        Vấn đề: `grid.best_score_` là kết quả trên **cùng dữ liệu** dùng để chọn tham số
        → **lạc quan** (optimistic bias).

        Giải pháp: **Nested CV** — 2 vòng lặp:
        - **Outer loop**: đánh giá mô hình (5-fold).
        - **Inner loop**: tuning hyperparameter (5-fold bên trong).

        ```
        Outer fold 1: [train_outer] → Inner CV tìm best params → test trên fold 1
        Outer fold 2: [train_outer] → Inner CV tìm best params → test trên fold 2
        ...
        ```
        """
    )
    return


@app.cell
def __(
    GridSearchCV,
    Pipeline,
    SVC,
    StandardScaler,
    StratifiedKFold,
    X,
    cross_val_score,
    y,
):
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

    pipe_nested = Pipeline([
        ("sc", StandardScaler()),
        ("svm", SVC()),
    ])
    param_grid_nested = {
        "svm__C": [0.1, 1, 10],
        "svm__gamma": ["scale", 0.01, 0.1],
    }

    # Inner: tuning
    clf = GridSearchCV(
        pipe_nested, param_grid_nested,
        cv=inner_cv, scoring="accuracy", n_jobs=-1,
    )

    # Outer: đánh giá
    nested_scores = cross_val_score(clf, X, y, cv=outer_cv, scoring="accuracy")
    print(f"Nested CV accuracy: {nested_scores.mean():.4f} ± {nested_scores.std():.4f}")
    print(f"(So với grid.best_score_ = {0.9824:.4f} — nested thường thấp hơn một chút)")
    return clf, inner_cv, nested_scores, outer_cv, param_grid_nested, pipe_nested


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Mẹo thực tế

        1. **Bắt đầu đơn giản**: thử mô hình mặc định trước, chỉ tune khi cần.
        2. **Ưu tiên tham số quan trọng nhất**:
           - SVM: `C`, `gamma`.
           - RF: `n_estimators`, `max_depth`.
           - XGBoost: `learning_rate`, `n_estimators`, `max_depth`.
        3. **Dùng log-scale** cho C, gamma, learning_rate: `np.logspace(-3, 3, 7)`.
        4. **Giới hạn thời gian**: `GridSearchCV(..., refit=True)` → model tốt nhất sẵn sàng predict.
        5. **Lưu kết quả**: `joblib.dump(grid.best_estimator_, "model.pkl")`.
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
        Trên digits, dùng `RandomizedSearchCV` tune `KNeighborsClassifier`:
          - `n_neighbors`: [1, 3, 5, 7, 9, 11, 15, 21]
          - `weights`: ["uniform", "distance"]
          - `metric`: ["euclidean", "manhattan"]
        In best params và accuracy.

        ### Bài 2
        Trên California Housing, tune `Ridge` với `alpha` từ `np.logspace(-4, 4, 20)`.
        Vẽ R² theo alpha.

        ### Bài 3
        Thực hiện Nested CV cho RandomForest trên breast cancer. So sánh
        `grid.best_score_` (inner) với nested score (outer). Chênh bao nhiêu?

        ### Bài 4
        Tạo Pipeline: `StandardScaler → PCA → RandomForest`. Tune đồng thời
        `pca__n_components` và `clf__n_estimators`. In best params.
        """
    )
    return


@app.cell
def __(Pipeline, RandomizedSearchCV, StandardScaler, X, y):
    # ========== BÀI 1 ==========
    from sklearn.neighbors import KNeighborsClassifier
    pipe_b1 = Pipeline([
        ("sc", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    param_b1 = {
        "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }
    rs_b1 = RandomizedSearchCV(
        pipe_b1, param_b1, n_iter=20,
        cv=5, scoring="accuracy", random_state=42, n_jobs=-1,
    ).fit(X, y)
    print(f"Best: {rs_b1.best_params_}")
    print(f"Best CV: {rs_b1.best_score_:.4f}")
    return KNeighborsClassifier, param_b1, pipe_b1, rs_b1


@app.cell
def __(GridSearchCV, Pipeline, StandardScaler, np, plt):
    # ========== BÀI 2 ==========
    from sklearn.datasets import fetch_california_housing
    from sklearn.linear_model import Ridge

    cal = fetch_california_housing()
    pipe_b2 = Pipeline([("sc", StandardScaler()), ("ridge", Ridge())])
    alphas = np.logspace(-4, 4, 20)
    grid_b2 = GridSearchCV(
        pipe_b2, {"ridge__alpha": alphas},
        cv=5, scoring="r2", n_jobs=-1,
    ).fit(cal.data, cal.target)

    means = grid_b2.cv_results_["mean_test_score"]
    fig_b2, ax_b2 = plt.subplots(figsize=(7, 3.5))
    ax_b2.semilogx(alphas, means, "o-")
    ax_b2.axvline(grid_b2.best_params_["ridge__alpha"],
                  color="red", linestyle="--", label="best α")
    ax_b2.set_xlabel("alpha")
    ax_b2.set_ylabel("R² (CV)")
    ax_b2.set_title(f"Ridge tuning — best α={grid_b2.best_params_['ridge__alpha']:.4f}")
    ax_b2.legend()
    fig_b2
    return Ridge, alphas, ax_b2, cal, fetch_california_housing, fig_b2, grid_b2, means, pipe_b2


@app.cell
def __(
    GridSearchCV,
    RandomForestClassifier,
    StratifiedKFold,
    X,
    cross_val_score,
    y,
):
    # ========== BÀI 3 ==========
    inner = StratifiedKFold(5, shuffle=True, random_state=0)
    outer = StratifiedKFold(5, shuffle=True, random_state=1)

    grid_b3 = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10]},
        cv=inner, scoring="accuracy", n_jobs=-1,
    )
    # Inner best
    grid_b3.fit(X, y)
    print(f"Inner best_score_: {grid_b3.best_score_:.4f}")

    # Outer (nested)
    nested = cross_val_score(grid_b3, X, y, cv=outer, scoring="accuracy")
    print(f"Nested CV        : {nested.mean():.4f} ± {nested.std():.4f}")
    print(f"Chênh lệch       : {grid_b3.best_score_ - nested.mean():.4f}")
    return grid_b3, inner, nested, outer


@app.cell
def __(GridSearchCV, Pipeline, RandomForestClassifier, StandardScaler, X, y):
    # ========== BÀI 4 ==========
    from sklearn.decomposition import PCA as PCA_b4
    pipe_b4 = Pipeline([
        ("sc",  StandardScaler()),
        ("pca", PCA_b4()),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])
    grid_b4 = GridSearchCV(
        pipe_b4,
        {"pca__n_components": [5, 10, 20],
         "clf__n_estimators": [50, 100, 200]},
        cv=5, scoring="accuracy", n_jobs=-1,
    ).fit(X, y)
    print(f"Best: {grid_b4.best_params_}")
    print(f"Best CV: {grid_b4.best_score_:.4f}")
    return PCA_b4, grid_b4, pipe_b4


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - **GridSearch**: duyệt hết, chắc chắn nhưng chậm.
        - **RandomSearch**: nhanh, hiệu quả, dùng cho khám phá ban đầu.
        - **Bayesian**: thông minh nhất, dùng khi mỗi lần fit rất tốn.
        - Luôn tune **trong Pipeline** để tránh data leakage.
        - Dùng **Nested CV** khi cần báo cáo kết quả không thiên lệch.
        - Bước tiếp theo: **Ensemble & XGBoost** — kỹ thuật nâng cao.
        """
    )
    return


if __name__ == "__main__":
    app.run()
