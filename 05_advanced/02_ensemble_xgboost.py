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
        # 📔 Bài 5.2 — Ensemble Learning & XGBoost

        ## 🎯 Mục tiêu
        - Hiểu 3 chiến lược ensemble: **Bagging**, **Boosting**, **Stacking**.
        - Nắm cách hoạt động của **AdaBoost**, **Gradient Boosting**, **XGBoost**, **LightGBM**.
        - Biết khi nào dùng ensemble và cách tune.
        - XGBoost/LightGBM = **vũ khí mạnh nhất** cho dữ liệu dạng bảng (tabular).

        ## 📐 Tư tưởng cốt lõi
        > "Nhiều mô hình yếu kết hợp lại → mô hình mạnh."

        Giống như hỏi ý kiến 100 người bình thường thường tốt hơn hỏi 1 chuyên gia.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Ba chiến lược Ensemble

        ### 🟦 Bagging (Bootstrap Aggregating)
        - Train nhiều mô hình **song song** trên các tập con bootstrap.
        - Predict = bỏ phiếu / trung bình.
        - Giảm **variance** (chống overfit).
        - Đại diện: **Random Forest**.

        ### 🟧 Boosting
        - Train nhiều mô hình **tuần tự**, mỗi mô hình sửa lỗi của mô hình trước.
        - Giảm **bias** (tăng sức mạnh).
        - Đại diện: **AdaBoost**, **Gradient Boosting**, **XGBoost**, **LightGBM**.

        ### 🟥 Stacking
        - Train nhiều mô hình khác loại, dùng output của chúng làm **input cho meta-model**.
        - Kết hợp ưu điểm của nhiều thuật toán.
        - Phức tạp hơn, dùng trong competition.

        | Chiến lược | Giảm | Mô hình base | Song song? |
        |---|---|---|---|
        | Bagging | Variance | Cùng loại (cây) | ✅ |
        | Boosting | Bias | Cùng loại (cây yếu) | ❌ (tuần tự) |
        | Stacking | Cả hai | Khác loại | ✅ (level 0) |
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 2️⃣ AdaBoost — Boosting đầu tiên")
    return


@app.cell
def __():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.ensemble import (
        AdaBoostClassifier, GradientBoostingClassifier,
        RandomForestClassifier, VotingClassifier, StackingClassifier,
    )
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    return (
        AdaBoostClassifier,
        DecisionTreeClassifier,
        GradientBoostingClassifier,
        Pipeline,
        RandomForestClassifier,
        StackingClassifier,
        StandardScaler,
        VotingClassifier,
        accuracy_score,
        classification_report,
        cross_val_score,
        load_breast_cancer,
        train_test_split,
    )


@app.cell
def __(
    AdaBoostClassifier,
    DecisionTreeClassifier,
    cross_val_score,
    load_breast_cancer,
    train_test_split,
):
    data = load_breast_cancer()
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    # AdaBoost: nhiều cây yếu (stump) kết hợp
    ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=200, learning_rate=0.5, random_state=42,
    ).fit(Xtr, ytr)

    print(f"AdaBoost train: {ada.score(Xtr, ytr):.4f}")
    print(f"AdaBoost test : {ada.score(Xte, yte):.4f}")
    return X, Xte, Xtr, ada, data, y, yte, ytr


@app.cell
def __(mo):
    mo.md(
        r"""
        ### AdaBoost hoạt động thế nào?
        1. Gán trọng số bằng nhau cho mọi mẫu.
        2. Train cây yếu (stump, depth=1).
        3. Tăng trọng số cho các mẫu bị **phân loại sai**.
        4. Train cây tiếp theo tập trung vào mẫu khó.
        5. Lặp lại. Predict cuối = weighted vote.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 3️⃣ Gradient Boosting — mạnh hơn AdaBoost")
    return


@app.cell
def __(GradientBoostingClassifier, Xte, Xtr, yte, ytr):
    gb = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1,
        max_depth=3, random_state=42,
    ).fit(Xtr, ytr)
    print(f"GradientBoosting train: {gb.score(Xtr, ytr):.4f}")
    print(f"GradientBoosting test : {gb.score(Xte, yte):.4f}")
    return (gb,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ### Gradient Boosting hoạt động thế nào?
        1. Bắt đầu với dự đoán = mean(y).
        2. Tính **residual** (sai số) = y - ŷ.
        3. Train cây mới để **dự đoán residual**.
        4. Cập nhật: ŷ_new = ŷ_old + learning_rate × cây_mới.
        5. Lặp lại.

        Tham số quan trọng:
        - `n_estimators`: số cây (nhiều hơn = mạnh hơn nhưng chậm hơn).
        - `learning_rate`: bước nhảy (nhỏ hơn = ổn định hơn, cần nhiều cây hơn).
        - `max_depth`: độ sâu mỗi cây (thường 3–8).
        - **Trade-off**: `learning_rate` ↓ thì `n_estimators` ↑.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 4️⃣ XGBoost — vua của dữ liệu bảng")
    return


@app.cell
def __(Xte, Xtr, yte, ytr):
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(
            n_estimators=200, learning_rate=0.1,
            max_depth=4, subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ).fit(Xtr, ytr)
        print(f"XGBoost train: {xgb.score(Xtr, ytr):.4f}")
        print(f"XGBoost test : {xgb.score(Xte, yte):.4f}")
        xgb_available = True
    except ImportError:
        print("⚠️ XGBoost chưa cài. Chạy: pip install xgboost")
        xgb_available = False
        xgb = None
    return xgb, xgb_available


@app.cell
def __(mo):
    mo.md(
        r"""
        ### XGBoost cải tiến gì so với Gradient Boosting?

        | Cải tiến | Ý nghĩa |
        |---|---|
        | **Regularization** (L1/L2) | Chống overfit tốt hơn |
        | **Column subsampling** | Giống RF, tăng đa dạng |
        | **Weighted quantile sketch** | Xử lý dữ liệu lớn hiệu quả |
        | **Sparsity-aware** | Xử lý NaN tự động |
        | **Parallel tree building** | Nhanh hơn nhiều |
        | **Early stopping** | Dừng khi validation không cải thiện |

        ### Tham số quan trọng nhất:
        1. `learning_rate` (eta): 0.01–0.3
        2. `n_estimators`: 100–1000
        3. `max_depth`: 3–8
        4. `subsample`: 0.6–1.0
        5. `colsample_bytree`: 0.6–1.0
        6. `reg_alpha` (L1), `reg_lambda` (L2)
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 5️⃣ LightGBM — nhanh hơn XGBoost")
    return


@app.cell
def __(Xte, Xtr, yte, ytr):
    try:
        from lightgbm import LGBMClassifier
        lgbm = LGBMClassifier(
            n_estimators=200, learning_rate=0.1,
            max_depth=-1, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1,
        ).fit(Xtr, ytr)
        print(f"LightGBM train: {lgbm.score(Xtr, ytr):.4f}")
        print(f"LightGBM test : {lgbm.score(Xte, yte):.4f}")
        lgbm_available = True
    except ImportError:
        print("⚠️ LightGBM chưa cài. Chạy: pip install lightgbm")
        lgbm_available = False
        lgbm = None
    return lgbm, lgbm_available


@app.cell
def __(mo):
    mo.md(
        r"""
        ### LightGBM vs XGBoost

        | | XGBoost | LightGBM |
        |---|---|---|
        | Cách chia cây | Level-wise | **Leaf-wise** (nhanh hơn) |
        | Tốc độ | Nhanh | **Rất nhanh** |
        | Bộ nhớ | Vừa | **Ít hơn** |
        | Categorical | Cần encode | **Hỗ trợ native** |
        | Khi nào dùng | Tập vừa | **Tập lớn** (>10k mẫu) |
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 6️⃣ So sánh tất cả mô hình")
    return


@app.cell
def __(
    AdaBoostClassifier,
    DecisionTreeClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    X,
    cross_val_score,
    pd,
    plt,
    sns,
    y,
):
    models_compare = {
        "DTree":    DecisionTreeClassifier(max_depth=5, random_state=42),
        "RF":       RandomForestClassifier(200, random_state=42, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=42),
        "GradBoost": GradientBoostingClassifier(200, random_state=42),
    }

    # Thêm XGBoost/LightGBM nếu có
    try:
        from xgboost import XGBClassifier
        models_compare["XGBoost"] = XGBClassifier(
            200, learning_rate=0.1, use_label_encoder=False,
            eval_metric="logloss", random_state=42, n_jobs=-1,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        models_compare["LightGBM"] = LGBMClassifier(
            200, random_state=42, n_jobs=-1, verbose=-1,
        )
    except ImportError:
        pass

    results = {}
    for name, m in models_compare.items():
        sc = cross_val_score(m, X, y, cv=10, scoring="accuracy", n_jobs=-1)
        results[name] = sc
        print(f"{name:10s}: {sc.mean():.4f} ± {sc.std():.4f}")

    fig_cmp, ax_cmp = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=pd.DataFrame(results), ax=ax_cmp)
    ax_cmp.set_ylabel("Accuracy")
    ax_cmp.set_title("So sánh mô hình — 10-Fold CV")
    fig_cmp
    return ax_cmp, fig_cmp, m, models_compare, name, results, sc


@app.cell
def __(mo):
    mo.md("## 7️⃣ Early Stopping — tránh overfit")
    return


@app.cell
def __(Xte, Xtr, plt, xgb_available, yte, ytr):
    if xgb_available:
        from xgboost import XGBClassifier as XGB_es
        xgb_es = XGB_es(
            n_estimators=1000, learning_rate=0.05,
            max_depth=4, use_label_encoder=False,
            eval_metric="logloss", random_state=42,
            early_stopping_rounds=20,
        )
        xgb_es.fit(
            Xtr, ytr,
            eval_set=[(Xte, yte)],
            verbose=False,
        )
        print(f"Best iteration: {xgb_es.best_iteration}")
        print(f"Test accuracy : {xgb_es.score(Xte, yte):.4f}")

        # Vẽ learning curve
        results_es = xgb_es.evals_result()
        fig_es, ax_es = plt.subplots(figsize=(7, 3.5))
        ax_es.plot(results_es["validation_0"]["logloss"])
        ax_es.axvline(xgb_es.best_iteration, color="red",
                      linestyle="--", label=f"best iter={xgb_es.best_iteration}")
        ax_es.set_xlabel("Boosting round")
        ax_es.set_ylabel("Log-loss")
        ax_es.set_title("Early Stopping")
        ax_es.legend()
        fig_es
    else:
        print("XGBoost không khả dụng")
    return


@app.cell
def __(mo):
    mo.md("## 8️⃣ Voting & Stacking — kết hợp nhiều loại mô hình")
    return


@app.cell
def __(
    Pipeline,
    RandomForestClassifier,
    StandardScaler,
    VotingClassifier,
    X,
    cross_val_score,
    y,
):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    # Voting: kết hợp 3 mô hình khác loại
    voting = VotingClassifier(
        estimators=[
            ("lr",  Pipeline([("sc", StandardScaler()),
                              ("clf", LogisticRegression(max_iter=2000))])),
            ("rf",  RandomForestClassifier(100, random_state=42)),
            ("svm", Pipeline([("sc", StandardScaler()),
                              ("clf", SVC(probability=True))])),
        ],
        voting="soft",  # dùng xác suất
    )
    sc_vote = cross_val_score(voting, X, y, cv=5)
    print(f"Voting (soft): {sc_vote.mean():.4f} ± {sc_vote.std():.4f}")
    return LogisticRegression, SVC, sc_vote, voting


@app.cell
def __(
    Pipeline,
    RandomForestClassifier,
    StackingClassifier,
    StandardScaler,
    X,
    cross_val_score,
    y,
):
    from sklearn.linear_model import LogisticRegression as LR2
    from sklearn.svm import SVC as SVC2

    # Stacking: output của base models → meta-model
    stacking = StackingClassifier(
        estimators=[
            ("rf",  RandomForestClassifier(100, random_state=42)),
            ("svm", Pipeline([("sc", StandardScaler()), ("clf", SVC2())])),
        ],
        final_estimator=LR2(max_iter=2000),
        cv=5,
    )
    sc_stack = cross_val_score(stacking, X, y, cv=5)
    print(f"Stacking: {sc_stack.mean():.4f} ± {sc_stack.std():.4f}")
    return LR2, SVC2, sc_stack, stacking


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 9️⃣ Bài toán hồi quy — California Housing
        """
    )
    return


@app.cell
def __(cross_val_score, np, pd, plt, sns):
    from sklearn.datasets import fetch_california_housing
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

    cal = fetch_california_housing()
    models_reg = {
        "RF": RandomForestRegressor(200, random_state=42, n_jobs=-1),
        "GradBoost": GradientBoostingRegressor(200, learning_rate=0.1, random_state=42),
    }
    try:
        from xgboost import XGBRegressor
        models_reg["XGBoost"] = XGBRegressor(
            200, learning_rate=0.1, random_state=42, n_jobs=-1,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor
        models_reg["LightGBM"] = LGBMRegressor(
            200, random_state=42, n_jobs=-1, verbose=-1,
        )
    except ImportError:
        pass

    res_reg = {}
    for name, m in models_reg.items():
        rmse = -cross_val_score(
            m, cal.data, cal.target, cv=5,
            scoring="neg_root_mean_squared_error", n_jobs=-1,
        )
        res_reg[name] = rmse
        print(f"{name:10s}: RMSE = {rmse.mean():.4f} ± {rmse.std():.4f}")

    fig_reg, ax_reg = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=pd.DataFrame(res_reg), ax=ax_reg)
    ax_reg.set_ylabel("RMSE")
    ax_reg.set_title("Regression — California Housing")
    fig_reg
    return (
        GradientBoostingRegressor,
        RandomForestRegressor,
        ax_reg,
        cal,
        fetch_california_housing,
        fig_reg,
        m,
        models_reg,
        name,
        res_reg,
        rmse,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        ### Bài 1
        Trên digits, so sánh `GradientBoostingClassifier` vs `XGBClassifier` vs `LGBMClassifier`.
        Đo cả accuracy lẫn thời gian train.

        ### Bài 2
        Tune XGBoost trên breast cancer bằng `RandomizedSearchCV`:
          - `learning_rate`: [0.01, 0.05, 0.1, 0.2]
          - `n_estimators`: [100, 200, 500]
          - `max_depth`: [3, 4, 5, 6]
          - `subsample`: [0.6, 0.8, 1.0]

        ### Bài 3
        Xây `StackingClassifier` với 4 base models (LogReg, KNN, RF, SVM) và
        meta-model là `GradientBoostingClassifier`. So sánh với từng model đơn lẻ.

        ### Bài 4 (feature importance)
        Train XGBoost trên California Housing, vẽ top 10 feature importance.
        So sánh với feature importance của RandomForest.
        """
    )
    return


@app.cell
def __(GradientBoostingClassifier, cross_val_score):
    # ========== BÀI 1 ==========
    import time
    from sklearn.datasets import load_digits
    dg = load_digits()

    models_b1 = {"GradBoost": GradientBoostingClassifier(100, random_state=42)}
    try:
        from xgboost import XGBClassifier
        models_b1["XGBoost"] = XGBClassifier(
            100, use_label_encoder=False, eval_metric="mlogloss",
            random_state=42, n_jobs=-1,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        models_b1["LightGBM"] = LGBMClassifier(100, random_state=42, n_jobs=-1, verbose=-1)
    except ImportError:
        pass

    print("Model      | Accuracy | Time")
    for n_, m_ in models_b1.items():
        t0 = time.time()
        sc_ = cross_val_score(m_, dg.data, dg.target, cv=5, n_jobs=-1)
        t_ = time.time() - t0
        print(f"{n_:10s} | {sc_.mean():.4f}  | {t_:.2f}s")
    return dg, load_digits, m_, models_b1, n_, sc_, t0, t_, time


@app.cell
def __(X, y):
    # ========== BÀI 2 ==========
    from sklearn.model_selection import RandomizedSearchCV
    try:
        from xgboost import XGBClassifier as XGB_b2
        param_dist = {
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "n_estimators": [100, 200, 500],
            "max_depth": [3, 4, 5, 6],
            "subsample": [0.6, 0.8, 1.0],
        }
        rs = RandomizedSearchCV(
            XGB_b2(use_label_encoder=False, eval_metric="logloss",
                   random_state=42, n_jobs=-1),
            param_dist, n_iter=30, cv=5,
            scoring="accuracy", random_state=42, n_jobs=-1,
        ).fit(X, y)
        print(f"Best: {rs.best_params_}")
        print(f"Best CV: {rs.best_score_:.4f}")
    except ImportError:
        print("XGBoost không khả dụng")
    return RandomizedSearchCV, param_dist, rs


@app.cell
def __(
    GradientBoostingClassifier,
    Pipeline,
    RandomForestClassifier,
    StackingClassifier,
    StandardScaler,
    X,
    cross_val_score,
    y,
):
    # ========== BÀI 3 ==========
    from sklearn.linear_model import LogisticRegression as LR_b3
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC as SVC_b3

    stack_b3 = StackingClassifier(
        estimators=[
            ("lr",  Pipeline([("sc", StandardScaler()), ("m", LR_b3(max_iter=2000))])),
            ("knn", Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier(5))])),
            ("rf",  RandomForestClassifier(100, random_state=42)),
            ("svm", Pipeline([("sc", StandardScaler()), ("m", SVC_b3())])),
        ],
        final_estimator=GradientBoostingClassifier(100, random_state=42),
        cv=5,
    )
    sc_b3 = cross_val_score(stack_b3, X, y, cv=5)
    print(f"Stacking 4 models: {sc_b3.mean():.4f} ± {sc_b3.std():.4f}")
    return KNeighborsClassifier, LR_b3, SVC_b3, sc_b3, stack_b3


@app.cell
def __(RandomForestRegressor, cal, pd, plt, sns):
    # ========== BÀI 4 ==========
    rf_cal = RandomForestRegressor(200, random_state=42, n_jobs=-1).fit(
        cal.data, cal.target
    )
    imp_rf = pd.DataFrame({
        "feature": cal.feature_names,
        "RF_importance": rf_cal.feature_importances_,
    })

    try:
        from xgboost import XGBRegressor
        xgb_cal = XGBRegressor(200, random_state=42, n_jobs=-1).fit(
            cal.data, cal.target
        )
        imp_rf["XGB_importance"] = xgb_cal.feature_importances_
    except ImportError:
        imp_rf["XGB_importance"] = 0

    imp_rf = imp_rf.sort_values("RF_importance", ascending=True)

    fig_b4, axs_b4 = plt.subplots(1, 2, figsize=(12, 4))
    sns.barplot(data=imp_rf, y="feature", x="RF_importance", ax=axs_b4[0])
    axs_b4[0].set_title("RandomForest")
    sns.barplot(data=imp_rf, y="feature", x="XGB_importance", ax=axs_b4[1])
    axs_b4[1].set_title("XGBoost")
    fig_b4.tight_layout()
    fig_b4
    return axs_b4, fig_b4, imp_rf, rf_cal


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - **Bagging** (RF): giảm variance, song song, ổn định.
        - **Boosting** (XGBoost, LightGBM): giảm bias, tuần tự, mạnh nhất cho tabular data.
        - **Stacking**: kết hợp nhiều loại mô hình, phức tạp nhưng mạnh.
        - XGBoost/LightGBM = **default choice** cho mọi cuộc thi Kaggle với dữ liệu bảng.
        - Luôn dùng **early stopping** để tránh overfit.
        - Bước tiếp theo: **Neural Network** — bước đầu vào Deep Learning.
        """
    )
    return


if __name__ == "__main__":
    app.run()
