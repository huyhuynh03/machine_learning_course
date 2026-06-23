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
        # 📗 Bài 2.4 — Decision Tree & Random Forest

        ## 🎯 Mục tiêu
        - Hiểu cách cây quyết định **chia dữ liệu**: Gini / Entropy / MSE.
        - Nắm cách kiểm soát overfit qua `max_depth`, `min_samples_*`.
        - Hiểu tư tưởng **bagging** và vì sao Random Forest mạnh hơn 1 cây.
        - Đọc được **feature importance**.

        ## 📐 Khi nào dùng?
        - Khi cần mô hình **không đòi hỏi scaling** (không cần StandardScaler).
        - Khi muốn **giải thích** được quyết định (decision tree visualizable).
        - Random Forest là **default safe bet** cho gần như mọi bài toán tabular.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Decision Tree — Cây quyết định

        ### Trực giác
        Mô phỏng cách con người ra quyết định: lần lượt đặt câu hỏi nhị phân.

        ```
        Tuổi >= 30?
        ├── Yes → Lương >= 20tr?
        │         ├── Yes → Mua xe
        │         └── No  → Không mua
        └── No  → Đã có gia đình?
                  ├── Yes → Mua xe
                  └── No  → Không mua
        ```

        ### Cách cây "học"
        Tại mỗi node, thuật toán tìm câu hỏi (feature + ngưỡng) sao cho **chia dữ liệu**
        thành hai nhóm "thuần khiết" nhất có thể.

        ### Hai chỉ số "thuần khiết" cho phân loại:

        - **Gini impurity**: $G = 1 - \sum p_i^2$
        - **Entropy**: $H = -\sum p_i \log_2 p_i$

        Cả hai đều = 0 khi node hoàn toàn thuần (chỉ 1 lớp), max khi các lớp đều bằng nhau.

        Với hồi quy: dùng **MSE** thay vì Gini/Entropy.
        """
    )
    return


@app.cell
def __(np, plt):
    # Vẽ Gini và Entropy theo p
    p = np.linspace(0.001, 0.999, 200)
    gini = 2 * p * (1 - p)
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    miscls = np.minimum(p, 1 - p)

    fig_im, ax_im = plt.subplots(figsize=(7, 3.5))
    ax_im.plot(p, gini, label="Gini")
    ax_im.plot(p, entropy / 2, label="Entropy/2")  # chia 2 để cùng scale
    ax_im.plot(p, miscls, label="Misclass", linestyle="--")
    ax_im.set_xlabel("p (xác suất lớp 1)")
    ax_im.set_ylabel("Impurity")
    ax_im.set_title("Các chỉ số 'thuần khiết'")
    ax_im.legend()
    fig_im
    return ax_im, entropy, fig_im, gini, miscls, p


@app.cell
def __(mo):
    mo.md("## 2️⃣ Decision Tree với scikit-learn")
    return


@app.cell
def __():
    from sklearn.tree import DecisionTreeClassifier, plot_tree
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    return (
        DecisionTreeClassifier,
        X,
        iris,
        load_iris,
        plot_tree,
        train_test_split,
        y,
    )


@app.cell
def __(DecisionTreeClassifier, X, train_test_split, y):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    tree = DecisionTreeClassifier(
        max_depth=3, criterion="gini", random_state=42
    ).fit(Xtr, ytr)
    print(f"Train accuracy: {tree.score(Xtr, ytr):.4f}")
    print(f"Test  accuracy: {tree.score(Xte, yte):.4f}")
    return Xte, Xtr, tree, yte, ytr


@app.cell
def __(iris, plot_tree, plt, tree):
    fig_t, ax_t = plt.subplots(figsize=(14, 7))
    plot_tree(
        tree, feature_names=iris.feature_names,
        class_names=list(iris.target_names),
        filled=True, rounded=True, ax=ax_t,
    )
    ax_t.set_title("Decision Tree (max_depth=3)")
    fig_t
    return ax_t, fig_t


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 3️⃣ Overfitting và cách kiểm soát

        Cây quyết định **dễ overfit cực mạnh**: nếu không giới hạn, nó sẽ học thuộc lòng training set.

        Các tham số quan trọng:

        | Tham số | Ý nghĩa |
        |---|---|
        | `max_depth` | Độ sâu tối đa. Càng nhỏ càng tổng quát hoá tốt. |
        | `min_samples_split` | Số mẫu tối thiểu để chia node (mặc định 2). |
        | `min_samples_leaf` | Số mẫu tối thiểu ở mỗi lá. |
        | `max_features` | Số feature xét tại mỗi split. |
        | `ccp_alpha` | Cost complexity pruning — cắt tỉa sau khi train. |
        """
    )
    return


@app.cell
def __(DecisionTreeClassifier, Xte, Xtr, plt, yte, ytr):
    depths = list(range(1, 20))
    train_scores, test_scores = [], []
    for d in depths:
        t = DecisionTreeClassifier(max_depth=d, random_state=42).fit(Xtr, ytr)
        train_scores.append(t.score(Xtr, ytr))
        test_scores.append(t.score(Xte, yte))

    fig_d, ax_d = plt.subplots(figsize=(7, 3.5))
    ax_d.plot(depths, train_scores, "o-", label="train")
    ax_d.plot(depths, test_scores, "o-", label="test")
    ax_d.set_xlabel("max_depth")
    ax_d.set_ylabel("accuracy")
    ax_d.set_title("Train vs Test theo max_depth — quan sát overfit")
    ax_d.legend()
    fig_d
    return ax_d, d, depths, fig_d, t, test_scores, train_scores


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Random Forest — Tập hợp nhiều cây

        ### Tư tưởng "Bagging" (Bootstrap Aggregating)
        1. Sinh ra `n_estimators` tập con của training set bằng **bootstrap sampling**
           (lấy có hoàn lại).
        2. Train 1 cây trên mỗi tập con.
        3. Tại mỗi node, chỉ xét **subset ngẫu nhiên các feature** (`max_features`)
           để tăng đa dạng.
        4. Predict = bỏ phiếu đa số (phân loại) / trung bình (hồi quy).

        ### Vì sao mạnh?
        - Mỗi cây overfit theo cách khác nhau → trung bình **triệt tiêu phương sai**.
        - Cá nhân yếu, tập thể mạnh.
        - Ít cần tinh chỉnh, hiệu quả ngay với tham số mặc định.
        """
    )
    return


@app.cell
def __():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    return RandomForestClassifier, classification_report


@app.cell
def __(
    RandomForestClassifier,
    Xte,
    Xtr,
    classification_report,
    iris,
    yte,
    ytr,
):
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None,
        random_state=42, n_jobs=-1,
    ).fit(Xtr, ytr)

    print(f"Train: {rf.score(Xtr, ytr):.4f} | Test: {rf.score(Xte, yte):.4f}")
    print(classification_report(yte, rf.predict(Xte),
                                target_names=iris.target_names))
    return (rf,)


@app.cell
def __(mo):
    mo.md("## 5️⃣ Feature Importance — đặc trưng nào quan trọng?")
    return


@app.cell
def __(iris, pd, plt, rf, sns):
    imp = pd.DataFrame({
        "feature": iris.feature_names,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=True)

    fig_i, ax_i = plt.subplots(figsize=(7, 3.5))
    sns.barplot(data=imp, y="feature", x="importance", ax=ax_i)
    ax_i.set_title("Random Forest feature importance")
    fig_i
    return ax_i, fig_i, imp


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Bài toán thực tế — Phân loại Titanic
        """
    )
    return


@app.cell
def __(np, pd, train_test_split):
    URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    try:
        df_raw = pd.read_csv(URL)
        loaded = True
    except Exception:
        # fallback: tạo dữ liệu giả lập
        rng_t = np.random.default_rng(0)
        n = 800
        df_raw = pd.DataFrame({
            "Survived": rng_t.integers(0, 2, n),
            "Pclass":   rng_t.integers(1, 4, n),
            "Sex":      rng_t.choice(["male", "female"], n),
            "Age":      rng_t.normal(30, 12, n).clip(1, 80),
            "SibSp":    rng_t.integers(0, 5, n),
            "Parch":    rng_t.integers(0, 4, n),
            "Fare":     rng_t.exponential(30, n),
            "Embarked": rng_t.choice(["S", "C", "Q"], n),
        })
        loaded = False
    print("Loaded online:", loaded, "| shape:", df_raw.shape)

    # Tiền xử lý
    df_t = df_raw[["Survived", "Pclass", "Sex", "Age",
                   "SibSp", "Parch", "Fare", "Embarked"]].copy()
    df_t["Age"]      = df_t["Age"].fillna(df_t["Age"].median())
    df_t["Embarked"] = df_t["Embarked"].fillna(df_t["Embarked"].mode()[0])
    df_t["Fare"]     = df_t["Fare"].fillna(df_t["Fare"].median())
    df_t = pd.get_dummies(df_t, columns=["Sex", "Embarked"], drop_first=True)

    Xt = df_t.drop(columns="Survived")
    yt = df_t["Survived"]
    Xt_tr, Xt_te, yt_tr, yt_te = train_test_split(
        Xt, yt, test_size=0.2, random_state=42, stratify=yt,
    )
    print("Features:", list(Xt.columns))
    return (
        URL,
        Xt,
        Xt_te,
        Xt_tr,
        df_raw,
        df_t,
        loaded,
        yt,
        yt_te,
        yt_tr,
    )


@app.cell
def __(
    DecisionTreeClassifier,
    RandomForestClassifier,
    Xt_te,
    Xt_tr,
    yt_te,
    yt_tr,
):
    dtc = DecisionTreeClassifier(
        max_depth=5, random_state=42
    ).fit(Xt_tr, yt_tr)
    rfc = RandomForestClassifier(
        n_estimators=300, max_depth=None,
        random_state=42, n_jobs=-1,
    ).fit(Xt_tr, yt_tr)

    print(f"Decision Tree  - Train: {dtc.score(Xt_tr, yt_tr):.4f} | Test: {dtc.score(Xt_te, yt_te):.4f}")
    print(f"Random Forest  - Train: {rfc.score(Xt_tr, yt_tr):.4f} | Test: {rfc.score(Xt_te, yt_te):.4f}")
    return dtc, rfc


@app.cell
def __(Xt, pd, plt, rfc, sns):
    imp_t = pd.DataFrame({
        "feature": Xt.columns,
        "importance": rfc.feature_importances_,
    }).sort_values("importance", ascending=True)

    fig_ti, ax_ti = plt.subplots(figsize=(7, 4))
    sns.barplot(data=imp_t, y="feature", x="importance", ax=ax_ti)
    ax_ti.set_title("Titanic — Feature importance (RandomForest)")
    fig_ti
    return ax_ti, fig_ti, imp_t


@app.cell
def __(mo):
    mo.md(
        r"""
        Quan sát: thường thì `Sex_male`, `Pclass`, `Fare`, `Age` chiếm hầu hết importance —
        khớp với câu nói nổi tiếng "phụ nữ và trẻ em hạng 1 trước".
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Decision Tree / Random Forest cho hồi quy

        Cùng ý tưởng nhưng tiêu chí chia là **MSE**. Predict tại lá = mean của y trong lá đó.
        """
    )
    return


@app.cell
def __():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.datasets import fetch_california_housing
    from sklearn.metrics import r2_score
    return RandomForestRegressor, fetch_california_housing, r2_score


@app.cell
def __(
    RandomForestRegressor,
    fetch_california_housing,
    r2_score,
    train_test_split,
):
    cal = fetch_california_housing(as_frame=True)
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        cal.data, cal.target, test_size=0.2, random_state=42
    )
    rfr = RandomForestRegressor(
        n_estimators=200, max_depth=None,
        random_state=42, n_jobs=-1,
    ).fit(Xc_tr, yc_tr)
    print(f"R² test: {r2_score(yc_te, rfr.predict(Xc_te)):.4f}")
    return Xc_te, Xc_tr, cal, rfr, yc_te, yc_tr


@app.cell
def __(mo):
    mo.md(
        r"""
        > 💡 So với Linear Regression (R² ≈ 0.58), Random Forest thường đạt R² ≈ 0.80
        > trên dataset này — chứng tỏ quan hệ là **phi tuyến**.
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
        Trên Titanic, vẽ confusion matrix của RandomForest. Mô hình hay nhầm gì?

        ### Bài 2
        Đổi `n_estimators` của RandomForest qua `[10, 50, 100, 300, 500]`. Vẽ accuracy.
        Có phải càng nhiều cây càng tốt không? Tốc độ train ra sao?

        ### Bài 3
        So sánh `criterion="gini"` vs `criterion="entropy"` cho `DecisionTreeClassifier`.
        Khác biệt có lớn không?

        ### Bài 4 (Out-Of-Bag score)
        RandomForest có thể tự đánh giá mà không cần test set bằng OOB samples.
        Set `oob_score=True` rồi in `rf.oob_score_`. So sánh với accuracy trên test.
        """
    )
    return


@app.cell
def __(Xt_te, plt, rfc, sns, yt_te):
    # ========== BÀI 1 ==========
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(yt_te, rfc.predict(Xt_te))
    fig_b1, ax_b1 = plt.subplots(figsize=(4.5, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Died", "Survived"],
                yticklabels=["Died", "Survived"], ax=ax_b1)
    ax_b1.set_xlabel("Dự đoán")
    ax_b1.set_ylabel("Thực tế")
    ax_b1.set_title("Titanic — Confusion Matrix")
    fig_b1
    return ax_b1, cm, confusion_matrix, fig_b1


@app.cell
def __(RandomForestClassifier, Xt_te, Xt_tr, plt, yt_te, yt_tr):
    # ========== BÀI 2 ==========
    import time
    n_estimators_list = [10, 50, 100, 300, 500]
    accs, times = [], []
    for n_est in n_estimators_list:
        t0 = time.time()
        m = RandomForestClassifier(
            n_estimators=n_est, random_state=42, n_jobs=-1
        ).fit(Xt_tr, yt_tr)
        times.append(time.time() - t0)
        accs.append(m.score(Xt_te, yt_te))

    fig_b2, ax_b2 = plt.subplots(1, 2, figsize=(11, 3.5))
    ax_b2[0].plot(n_estimators_list, accs, "o-")
    ax_b2[0].set_xlabel("n_estimators")
    ax_b2[0].set_ylabel("test acc")
    ax_b2[0].set_title("Accuracy")

    ax_b2[1].plot(n_estimators_list, times, "o-", color="red")
    ax_b2[1].set_xlabel("n_estimators")
    ax_b2[1].set_ylabel("seconds")
    ax_b2[1].set_title("Train time")
    fig_b2.tight_layout()
    fig_b2
    return accs, ax_b2, fig_b2, m, n_est, n_estimators_list, t0, time, times


@app.cell
def __(DecisionTreeClassifier, Xt_te, Xt_tr, yt_te, yt_tr):
    # ========== BÀI 3 ==========
    for crit in ["gini", "entropy"]:
        m_b3 = DecisionTreeClassifier(
            max_depth=5, criterion=crit, random_state=42
        ).fit(Xt_tr, yt_tr)
        print(f"criterion={crit:8s} → test acc = {m_b3.score(Xt_te, yt_te):.4f}")
    return crit, m_b3


@app.cell
def __(RandomForestClassifier, Xt_te, Xt_tr, yt_te, yt_tr):
    # ========== BÀI 4 ==========
    rf_oob = RandomForestClassifier(
        n_estimators=300, oob_score=True,
        random_state=42, n_jobs=-1,
    ).fit(Xt_tr, yt_tr)
    print(f"OOB score : {rf_oob.oob_score_:.4f}")
    print(f"Test score: {rf_oob.score(Xt_te, yt_te):.4f}")
    return (rf_oob,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - Decision Tree: trực quan, không cần scaling, **dễ overfit** → cần giới hạn depth.
        - Random Forest: bagging nhiều cây, **mạnh và an toàn** ngay với tham số mặc định.
        - Feature importance giúp giải thích model & chọn lọc đặc trưng.
        - Bước tiếp theo: **SVM** — kernel trick mở ra biên phi tuyến.
        """
    )
    return


if __name__ == "__main__":
    app.run()
