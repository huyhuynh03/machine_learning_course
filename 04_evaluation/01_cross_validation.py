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
        # 📕 Bài 4.1 — Cross-Validation & Model Evaluation

        ## 🎯 Mục tiêu
        - Hiểu vì sao **chỉ train/test split** là chưa đủ.
        - Nắm vững **K-Fold Cross-Validation** và các biến thể.
        - Chọn đúng **metric** cho từng loại bài toán.
        - Tránh **data leakage** — sai lầm phổ biến nhất.

        ## 🤔 Vì sao cần Cross-Validation?
        - Một lần split duy nhất → kết quả **phụ thuộc vào cách chia** (may rủi).
        - Tập test nhỏ → variance cao, không đáng tin.
        - CV cho ước lượng **ổn định hơn** về hiệu năng thật sự của mô hình.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ K-Fold Cross-Validation

        Chia tập train thành **K phần** (folds) bằng nhau:
        - Lần 1: fold 1 làm validation, fold 2–K làm train.
        - Lần 2: fold 2 làm validation, fold 1,3–K làm train.
        - ...
        - Lần K: fold K làm validation, fold 1–(K-1) làm train.

        Kết quả cuối = **trung bình** accuracy qua K lần.

        ### Các biến thể:
        | Phương pháp | Khi nào dùng |
        |---|---|
        | **KFold** | Mặc định, dữ liệu đủ lớn |
        | **StratifiedKFold** | Phân loại, giữ tỷ lệ lớp trong mỗi fold |
        | **RepeatedKFold** | Muốn ước lượng ổn định hơn (lặp nhiều lần) |
        | **LeaveOneOut** | Tập rất nhỏ (<50 mẫu) |
        | **TimeSeriesSplit** | Dữ liệu chuỗi thời gian (không shuffle!) |
        | **GroupKFold** | Cùng nhóm (vd: cùng bệnh nhân) không được ở cả train & val |
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 2️⃣ Cross-Validation trong scikit-learn")
    return


@app.cell
def __():
    from sklearn.datasets import load_iris
    from sklearn.model_selection import (
        cross_val_score, cross_validate,
        KFold, StratifiedKFold, RepeatedStratifiedKFold,
    )
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    return (
        KFold,
        KNeighborsClassifier,
        LogisticRegression,
        Pipeline,
        RandomForestClassifier,
        RepeatedStratifiedKFold,
        StandardScaler,
        StratifiedKFold,
        cross_val_score,
        cross_validate,
        load_iris,
    )


@app.cell
def __(
    LogisticRegression,
    Pipeline,
    StandardScaler,
    cross_val_score,
    load_iris,
    np,
):
    iris = load_iris()
    X, y = iris.data, iris.target

    # Pipeline: scale + model (tránh data leakage!)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000)),
    ])

    scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    print(f"5-Fold CV accuracy: {scores}")
    print(f"Mean: {scores.mean():.4f} ± {scores.std():.4f}")
    return X, iris, pipe, scores, y


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 3️⃣ ⚠️ Data Leakage — sai lầm phổ biến nhất

        **Data leakage** = thông tin từ tập test "rò rỉ" vào quá trình train.

        ### Ví dụ sai:
        ```python
        # ❌ SAI: scale trên TOÀN BỘ dữ liệu trước khi split
        scaler = StandardScaler().fit(X)
        X_scaled = scaler.transform(X)
        scores = cross_val_score(model, X_scaled, y, cv=5)
        ```
        Vấn đề: mean/std tính từ cả validation fold → mô hình "nhìn trước" dữ liệu test.

        ### Cách đúng:
        ```python
        # ✅ ĐÚNG: dùng Pipeline — scale chỉ fit trên train fold
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression()),
        ])
        scores = cross_val_score(pipe, X, y, cv=5)
        ```

        **Quy tắc vàng**: mọi biến đổi phụ thuộc dữ liệu (scale, PCA, feature selection)
        phải nằm **trong Pipeline** hoặc được fit **chỉ trên train fold**.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 4️⃣ So sánh nhiều mô hình bằng CV")
    return


@app.cell
def __(
    KNeighborsClassifier,
    LogisticRegression,
    Pipeline,
    RandomForestClassifier,
    StandardScaler,
    StratifiedKFold,
    X,
    cross_val_score,
    np,
    pd,
    y,
):
    models = {
        "LogReg": Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "KNN-5": Pipeline([
            ("sc", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "RF-100": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        sc_ = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        results[name] = sc_
        print(f"{name:8s}: {sc_.mean():.4f} ± {sc_.std():.4f}")

    df_cv = pd.DataFrame(results)
    df_cv
    return cv, df_cv, model, models, name, results, sc_


@app.cell
def __(df_cv, plt, sns):
    fig_cv, ax_cv = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df_cv, ax=ax_cv)
    ax_cv.set_ylabel("Accuracy")
    ax_cv.set_title("So sánh mô hình qua 10-Fold CV")
    fig_cv
    return ax_cv, fig_cv


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Metrics cho phân loại — chọn đúng cái cần

        ### Bảng tổng hợp

        | Metric | Công thức | Khi nào dùng |
        |---|---|---|
        | **Accuracy** | (TP+TN)/Total | Lớp cân bằng |
        | **Precision** | TP/(TP+FP) | Khi FP đắt (spam filter) |
        | **Recall** | TP/(TP+FN) | Khi FN đắt (y tế) |
        | **F1** | 2·P·R/(P+R) | Cân bằng P & R |
        | **ROC-AUC** | Diện tích dưới ROC | Ranking, threshold-independent |
        | **Average Precision** | Diện tích dưới PR curve | Lớp mất cân bằng nặng |
        | **Log-loss** | Cross-entropy | Khi cần xác suất chính xác |

        ### Quy tắc chọn metric:
        1. Lớp **cân bằng** → accuracy hoặc F1 macro.
        2. Lớp **mất cân bằng** → F1, ROC-AUC, hoặc Average Precision.
        3. Cần **xác suất** → log-loss.
        4. Bài toán **đa lớp** → F1 macro / weighted.
        """
    )
    return


@app.cell
def __(
    Pipeline,
    StandardScaler,
    X,
    cross_validate,
    cv,
    y,
):
    from sklearn.linear_model import LogisticRegression as LR

    pipe_lr = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LR(max_iter=1000)),
    ])

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr",
    }
    cv_results = cross_validate(
        pipe_lr, X, y, cv=cv, scoring=scoring, return_train_score=True,
    )
    print("Metric         | Train       | Test")
    for metric in scoring:
        tr = cv_results[f"train_{metric}"]
        te = cv_results[f"test_{metric}"]
        print(f"{metric:15s}| {tr.mean():.4f}±{tr.std():.3f} | {te.mean():.4f}±{te.std():.3f}")
    return LR, cv_results, metric, pipe_lr, scoring, te, tr


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Metrics cho hồi quy

        | Metric | Ý nghĩa |
        |---|---|
        | **MSE** | Trung bình bình phương sai số |
        | **RMSE** | √MSE — cùng đơn vị với y |
        | **MAE** | Trung bình giá trị tuyệt đối sai số — robust với outlier |
        | **R²** | % phương sai được giải thích (1 = hoàn hảo, 0 = đoán mean) |
        | **MAPE** | % sai số trung bình — dễ hiểu cho business |

        ⚠️ Trong sklearn, scoring cho hồi quy dùng **neg_** prefix:
        `"neg_mean_squared_error"`, `"neg_root_mean_squared_error"`, `"r2"`.
        """
    )
    return


@app.cell
def __(Pipeline, StandardScaler, cross_val_score, np):
    from sklearn.datasets import fetch_california_housing
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor

    cal = fetch_california_housing()
    Xc, yc = cal.data, cal.target

    models_reg = {
        "LinearReg": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
        "Ridge":     Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "RF":        RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1),
    }

    print("Model      | RMSE (CV)       | R² (CV)")
    for name, m in models_reg.items():
        rmse = -cross_val_score(m, Xc, yc, cv=5,
                                scoring="neg_root_mean_squared_error")
        r2 = cross_val_score(m, Xc, yc, cv=5, scoring="r2")
        print(f"{name:10s} | {rmse.mean():.4f}±{rmse.std():.3f} | {r2.mean():.4f}±{r2.std():.3f}")
    return (
        LinearRegression,
        RandomForestRegressor,
        Ridge,
        Xc,
        cal,
        fetch_california_housing,
        m,
        models_reg,
        name,
        r2,
        rmse,
        yc,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Learning Curves — chẩn đoán overfit/underfit

        Vẽ accuracy theo **kích thước tập train**:
        - Train & test đều thấp → **underfit** (mô hình quá đơn giản).
        - Train cao, test thấp → **overfit** (cần thêm data hoặc regularize).
        - Cả hai cao và gần nhau → **tốt**.
        """
    )
    return


@app.cell
def __(Pipeline, StandardScaler, X, plt, y):
    from sklearn.model_selection import learning_curve
    from sklearn.svm import SVC

    pipe_svm = Pipeline([
        ("sc", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=1)),
    ])

    train_sizes, train_scores, test_scores = learning_curve(
        pipe_svm, X, y, cv=5,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring="accuracy", n_jobs=-1,
    )

    import numpy as np
    fig_lc, ax_lc = plt.subplots(figsize=(7, 4))
    ax_lc.plot(train_sizes, train_scores.mean(axis=1), "o-", label="train")
    ax_lc.plot(train_sizes, test_scores.mean(axis=1), "o-", label="CV test")
    ax_lc.fill_between(train_sizes,
                       train_scores.mean(1) - train_scores.std(1),
                       train_scores.mean(1) + train_scores.std(1), alpha=0.1)
    ax_lc.fill_between(train_sizes,
                       test_scores.mean(1) - test_scores.std(1),
                       test_scores.mean(1) + test_scores.std(1), alpha=0.1)
    ax_lc.set_xlabel("Training set size")
    ax_lc.set_ylabel("Accuracy")
    ax_lc.set_title("Learning Curve — SVM RBF trên Iris")
    ax_lc.legend()
    fig_lc
    return (
        SVC,
        ax_lc,
        fig_lc,
        learning_curve,
        np,
        pipe_svm,
        test_scores,
        train_scores,
        train_sizes,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 8️⃣ Validation Curve — chẩn đoán hyperparameter

        Vẽ accuracy theo **giá trị 1 hyperparameter** (vd: C, max_depth, k...).
        """
    )
    return


@app.cell
def __(Pipeline, StandardScaler, X, np, plt, y):
    from sklearn.model_selection import validation_curve
    from sklearn.svm import SVC as SVC2

    pipe_vc = Pipeline([("sc", StandardScaler()), ("clf", SVC2(kernel="rbf"))])
    C_range = np.logspace(-3, 3, 7)

    train_sc, test_sc = validation_curve(
        pipe_vc, X, y, param_name="clf__C",
        param_range=C_range, cv=5, scoring="accuracy", n_jobs=-1,
    )

    fig_vc, ax_vc = plt.subplots(figsize=(7, 4))
    ax_vc.semilogx(C_range, train_sc.mean(1), "o-", label="train")
    ax_vc.semilogx(C_range, test_sc.mean(1), "o-", label="CV test")
    ax_vc.set_xlabel("C")
    ax_vc.set_ylabel("Accuracy")
    ax_vc.set_title("Validation Curve — SVM C")
    ax_vc.legend()
    fig_vc
    return C_range, SVC2, ax_vc, fig_vc, pipe_vc, test_sc, train_sc, validation_curve


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        ### Bài 1
        Trên breast cancer, so sánh 5 mô hình bằng 10-Fold Stratified CV.
        Vẽ boxplot. Mô hình nào tốt nhất?

        ### Bài 2
        Vẽ learning curve cho `DecisionTreeClassifier(max_depth=None)` trên digits.
        Bạn thấy overfit hay underfit? Thử thêm `max_depth=5` — có cải thiện không?

        ### Bài 3
        Trên California Housing, dùng `cross_validate` với scoring
        `["neg_root_mean_squared_error", "r2"]`. So sánh Ridge vs RandomForest.

        ### Bài 4 (data leakage)
        Chứng minh data leakage bằng thí nghiệm:
          - Cách sai: `StandardScaler().fit_transform(X)` rồi `cross_val_score`.
          - Cách đúng: Pipeline.
          - So sánh kết quả. Sự khác biệt có lớn không?
        """
    )
    return


@app.cell
def __(
    KNeighborsClassifier,
    Pipeline,
    RandomForestClassifier,
    StandardScaler,
    StratifiedKFold,
    cross_val_score,
    pd,
    plt,
    sns,
):
    # ========== BÀI 1 ==========
    from sklearn.datasets import load_breast_cancer
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.svm import SVC as SVC_b1
    from sklearn.linear_model import LogisticRegression as LR_b1

    bc = load_breast_cancer()
    cv_b1 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    models_b1 = {
        "LogReg": Pipeline([("sc", StandardScaler()), ("m", LR_b1(max_iter=2000))]),
        "KNN-5":  Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier(5))]),
        "DTree":  DecisionTreeClassifier(max_depth=5, random_state=42),
        "RF":     RandomForestClassifier(100, random_state=42, n_jobs=-1),
        "SVM":    Pipeline([("sc", StandardScaler()), ("m", SVC_b1(C=1))]),
    }
    res_b1 = {}
    for n_, m_ in models_b1.items():
        res_b1[n_] = cross_val_score(m_, bc.data, bc.target, cv=cv_b1)
        print(f"{n_:6s}: {res_b1[n_].mean():.4f} ± {res_b1[n_].std():.4f}")

    fig_b1, ax_b1 = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=pd.DataFrame(res_b1), ax=ax_b1)
    ax_b1.set_title("Breast Cancer — 10-Fold CV")
    fig_b1
    return (
        DecisionTreeClassifier,
        LR_b1,
        SVC_b1,
        ax_b1,
        bc,
        cv_b1,
        fig_b1,
        load_breast_cancer,
        m_,
        models_b1,
        n_,
        res_b1,
    )


@app.cell
def __(DecisionTreeClassifier, learning_curve, np, plt):
    # ========== BÀI 2 ==========
    from sklearn.datasets import load_digits
    dg = load_digits()

    fig_b2, axs_b2 = plt.subplots(1, 2, figsize=(12, 4))
    for ax, depth, title in zip(axs_b2, [None, 5],
                                ["max_depth=None", "max_depth=5"]):
        dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
        sizes, tr_sc, te_sc = learning_curve(
            dt, dg.data, dg.target, cv=5,
            train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1,
        )
        ax.plot(sizes, tr_sc.mean(1), "o-", label="train")
        ax.plot(sizes, te_sc.mean(1), "o-", label="test")
        ax.set_title(title)
        ax.set_xlabel("train size")
        ax.set_ylabel("accuracy")
        ax.legend()
    fig_b2.tight_layout()
    fig_b2
    return ax, axs_b2, depth, dg, dt, fig_b2, load_digits, sizes, te_sc, title, tr_sc


@app.cell
def __(Pipeline, StandardScaler, cross_validate, np):
    # ========== BÀI 3 ==========
    from sklearn.datasets import fetch_california_housing as fch
    from sklearn.linear_model import Ridge as Ridge_b3
    from sklearn.ensemble import RandomForestRegressor as RFR_b3

    cal_b3 = fch()
    scoring_b3 = ["neg_root_mean_squared_error", "r2"]
    models_b3 = {
        "Ridge": Pipeline([("sc", StandardScaler()), ("m", Ridge_b3())]),
        "RF":    RFR_b3(n_estimators=50, random_state=42, n_jobs=-1),
    }
    for n_, m_ in models_b3.items():
        cv_r = cross_validate(m_, cal_b3.data, cal_b3.target,
                              cv=5, scoring=scoring_b3)
        rmse = -cv_r["test_neg_root_mean_squared_error"]
        r2 = cv_r["test_r2"]
        print(f"{n_:6s}: RMSE={rmse.mean():.4f}±{rmse.std():.3f} | R²={r2.mean():.4f}±{r2.std():.3f}")
    return RFR_b3, Ridge_b3, cal_b3, cv_r, fch, m_, models_b3, n_, r2, rmse, scoring_b3


@app.cell
def __(Pipeline, StandardScaler, X, cross_val_score, y):
    # ========== BÀI 4 ==========
    from sklearn.linear_model import LogisticRegression as LR_b4

    # Cách SAI: scale trước
    sc_wrong = StandardScaler().fit(X)
    X_leaked = sc_wrong.transform(X)
    scores_wrong = cross_val_score(
        LR_b4(max_iter=1000), X_leaked, y, cv=10
    )

    # Cách ĐÚNG: Pipeline
    pipe_right = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LR_b4(max_iter=1000)),
    ])
    scores_right = cross_val_score(pipe_right, X, y, cv=10)

    print(f"Cách SAI  (leakage): {scores_wrong.mean():.4f} ± {scores_wrong.std():.4f}")
    print(f"Cách ĐÚNG (pipeline): {scores_right.mean():.4f} ± {scores_right.std():.4f}")
    print("→ Trên Iris sự khác biệt nhỏ, nhưng trên tập lớn/phức tạp hơn nó có thể rất lớn!")
    return LR_b4, X_leaked, pipe_right, sc_wrong, scores_right, scores_wrong


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - **Luôn dùng CV** thay vì 1 lần split duy nhất.
        - Dùng **StratifiedKFold** cho phân loại, **TimeSeriesSplit** cho time-series.
        - Chọn metric phù hợp bài toán, **không mặc định accuracy**.
        - **Pipeline** = cách duy nhất đúng để tránh data leakage.
        - Learning curve & Validation curve = công cụ chẩn đoán overfit/underfit.
        - Bước tiếp theo: **Hyperparameter Tuning** — tìm tham số tối ưu.
        """
    )
    return


if __name__ == "__main__":
    app.run()
