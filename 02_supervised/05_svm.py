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
        # 📗 Bài 2.5 — Support Vector Machine (SVM)

        ## 🎯 Mục tiêu
        - Hiểu khái niệm **margin lớn nhất** và **support vectors**.
        - Phân biệt **hard margin** vs **soft margin** (vai trò của tham số `C`).
        - Nắm **kernel trick**: linear / polynomial / RBF.
        - Biết khi nào nên dùng SVM và khi nào tránh.

        ## 📐 Khi nào dùng SVM?
        - Dataset **vừa và nhỏ** (vài nghìn → vài chục nghìn mẫu).
        - Số chiều **cao** (vd: text với TF-IDF — SVM linear cực mạnh).
        - Bài toán cần ranh giới **rõ ràng**, có biên phi tuyến.
        - **Tránh** SVM khi: tập rất lớn (>100k mẫu) → quá chậm.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Trực giác — "Đường biên có biên độ lớn nhất"

        Với 2 lớp tách tuyến tính được, có **vô số** đường thẳng phân tách. SVM chọn
        đường thẳng có **margin** (khoảng cách tới điểm gần nhất của mỗi lớp) **lớn nhất**.

        Những điểm nằm ngay trên rìa của margin → **support vectors**, chúng quyết định toàn bộ mô hình.

        ### Tại sao margin lớn lại tốt?
        - Đường biên xa các điểm → ít nhạy với nhiễu.
        - Khả năng tổng quát hoá tốt hơn (theo lý thuyết VC dimension).
        """
    )
    return


@app.cell
def __(np, plt):
    from sklearn.svm import SVC

    rng = np.random.default_rng(0)
    X1 = rng.normal([0, 0], 0.6, (40, 2))
    X2 = rng.normal([3, 3], 0.6, (40, 2))
    X = np.vstack([X1, X2])
    y = np.hstack([np.zeros(40), np.ones(40)])

    svm_lin = SVC(kernel="linear", C=10).fit(X, y)

    # Vẽ
    fig_m, ax_m = plt.subplots(figsize=(7, 5))
    ax_m.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k")

    # Hyperplane: w·x + b = 0
    w = svm_lin.coef_[0]
    b = svm_lin.intercept_[0]
    xx = np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 100)
    yy = -(w[0] * xx + b) / w[1]
    margin = 1 / np.linalg.norm(w)
    yy_up = yy + margin * np.sqrt(1 + (w[0] / w[1]) ** 2)
    yy_dn = yy - margin * np.sqrt(1 + (w[0] / w[1]) ** 2)

    ax_m.plot(xx, yy, "k-", label="hyperplane")
    ax_m.plot(xx, yy_up, "k--", alpha=0.5)
    ax_m.plot(xx, yy_dn, "k--", alpha=0.5)
    ax_m.scatter(svm_lin.support_vectors_[:, 0],
                 svm_lin.support_vectors_[:, 1],
                 s=200, facecolors="none", edgecolors="green",
                 linewidths=2, label="support vectors")
    ax_m.legend()
    ax_m.set_title("SVM Linear — margin & support vectors")
    fig_m
    return SVC, X, X1, X2, ax_m, b, fig_m, margin, rng, svm_lin, w, xx, y, yy, yy_dn, yy_up


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Hard margin vs Soft margin — vai trò của `C`

        Trong thực tế, dữ liệu **hiếm khi** tách tuyến tính hoàn hảo. SVM cho phép
        một số điểm **vi phạm** margin, đổi lại biên ổn định hơn.

        Hàm mất mát:
        $$ \min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_i \xi_i $$

        - **C lớn**: phạt vi phạm nặng → margin hẹp, **dễ overfit** (giống hard margin).
        - **C nhỏ**: cho vi phạm nhiều hơn → margin rộng, **dễ underfit** nhưng ổn định.

        Quy tắc: thử `C = [0.01, 0.1, 1, 10, 100]` qua cross-validation.
        """
    )
    return


@app.cell
def __(SVC, np, plt):
    rng_s = np.random.default_rng(1)
    Xa = rng_s.normal([0, 0], 1.0, (50, 2))
    Xb = rng_s.normal([2.5, 2.5], 1.0, (50, 2))
    X_s = np.vstack([Xa, Xb])
    y_s = np.hstack([np.zeros(50), np.ones(50)])

    fig_c, axs_c = plt.subplots(1, 3, figsize=(15, 4))
    for ax, C_val in zip(axs_c, [0.01, 1, 100]):
        svm = SVC(kernel="linear", C=C_val).fit(X_s, y_s)
        h = 0.05
        x_min, x_max = X_s[:, 0].min() - 1, X_s[:, 0].max() + 1
        y_min, y_max = X_s[:, 1].min() - 1, X_s[:, 1].max() + 1
        xx_, yy_ = np.meshgrid(np.arange(x_min, x_max, h),
                               np.arange(y_min, y_max, h))
        Z = svm.decision_function(np.c_[xx_.ravel(), yy_.ravel()]).reshape(xx_.shape)
        ax.contourf(xx_, yy_, Z, levels=20, cmap="coolwarm", alpha=0.4)
        ax.contour(xx_, yy_, Z, levels=[-1, 0, 1],
                   colors="k", linestyles=["--", "-", "--"])
        ax.scatter(X_s[:, 0], X_s[:, 1], c=y_s, cmap="coolwarm",
                   edgecolors="k", s=30)
        ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1],
                   s=120, facecolors="none", edgecolors="green", linewidths=1.5)
        ax.set_title(f"C = {C_val}  ({len(svm.support_vectors_)} SVs)")
    fig_c.tight_layout()
    fig_c
    return C_val, X_s, Xa, Xb, Z, ax, axs_c, fig_c, h, rng_s, svm, x_max, x_min, xx_, y_max, y_min, y_s, yy_


@app.cell
def __(mo):
    mo.md(
        r"""
        Quan sát: C nhỏ → nhiều support vectors hơn, biên rộng và mượt hơn.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 3️⃣ Kernel Trick — phép màu của SVM

        Dữ liệu không tách được trong không gian gốc? **Đẩy nó lên không gian cao chiều**
        thông qua hàm $\phi$, ở đó nó trở thành tuyến tính.

        Vấn đề: tính $\phi(x)$ có thể rất tốn. Kernel trick: tính tích vô hướng
        $\phi(x_i) \cdot \phi(x_j)$ trực tiếp qua **kernel function**:

        | Kernel | Công thức | Khi nào dùng |
        |---|---|---|
        | **Linear** | $K(x,z) = x^\top z$ | Nhiều feature, ít sample (text TF-IDF). |
        | **Polynomial** | $(\gamma x^\top z + r)^d$ | Khi quan hệ là đa thức. |
        | **RBF** (Gaussian) | $\exp(-\gamma \|x-z\|^2)$ | **Mặc định an toàn** cho dữ liệu phi tuyến. |
        | **Sigmoid** | $\tanh(\gamma x^\top z + r)$ | Hiếm dùng, gần giống NN. |

        Tham số:
        - **`gamma`** (RBF): nhỏ → đường biên rất mượt; lớn → đường biên gấp khúc, dễ overfit.
        - **`C`**: như đã nói ở trên.
        """
    )
    return


@app.cell
def __(SVC, np, plt):
    from sklearn.datasets import make_circles, make_moons

    Xc, yc = make_circles(n_samples=200, noise=0.1, factor=0.4, random_state=0)

    fig_k, axs_k = plt.subplots(1, 3, figsize=(15, 4))
    for ax, kernel in zip(axs_k, ["linear", "poly", "rbf"]):
        svm = SVC(kernel=kernel, C=1, gamma="scale", degree=3).fit(Xc, yc)
        h = 0.05
        x_min, x_max = Xc[:, 0].min() - 0.5, Xc[:, 0].max() + 0.5
        y_min, y_max = Xc[:, 1].min() - 0.5, Xc[:, 1].max() + 0.5
        xx_, yy_ = np.meshgrid(np.arange(x_min, x_max, h),
                               np.arange(y_min, y_max, h))
        Z = svm.predict(np.c_[xx_.ravel(), yy_.ravel()]).reshape(xx_.shape)
        ax.contourf(xx_, yy_, Z, alpha=0.3, cmap="coolwarm")
        ax.scatter(Xc[:, 0], Xc[:, 1], c=yc, cmap="coolwarm",
                   edgecolors="k", s=30)
        ax.set_title(f"kernel={kernel}, acc={svm.score(Xc, yc):.3f}")
    fig_k.suptitle("Kernel khác nhau trên dữ liệu hình tròn")
    fig_k.tight_layout()
    fig_k
    return Xc, Z, ax, axs_k, fig_k, h, kernel, make_circles, make_moons, svm, x_max, x_min, xx_, y_max, y_min, yc, yy_


@app.cell
def __(mo):
    mo.md(
        r"""
        Kết luận:
        - Linear không tách được dữ liệu hình tròn.
        - **RBF tách hoàn hảo** mà không cần feature engineering thủ công.
        """
    )
    return


@app.cell
def __(SVC, np, plt):
    # Ảnh hưởng của gamma (RBF)
    rng_g = np.random.default_rng(0)
    Xg = rng_g.uniform(-3, 3, (200, 2))
    yg = ((Xg[:, 0] ** 2 + Xg[:, 1] ** 2) < 4).astype(int)

    fig_g, axs_g = plt.subplots(1, 3, figsize=(15, 4))
    for ax, g in zip(axs_g, [0.01, 1, 100]):
        svm_g = SVC(kernel="rbf", C=1, gamma=g).fit(Xg, yg)
        h = 0.05
        xx_, yy_ = np.meshgrid(
            np.arange(-3.5, 3.5, h), np.arange(-3.5, 3.5, h)
        )
        Z = svm_g.predict(np.c_[xx_.ravel(), yy_.ravel()]).reshape(xx_.shape)
        ax.contourf(xx_, yy_, Z, alpha=0.3, cmap="coolwarm")
        ax.scatter(Xg[:, 0], Xg[:, 1], c=yg, cmap="coolwarm",
                   edgecolors="k", s=20)
        ax.set_title(f"gamma = {g}")
    fig_g.suptitle("Tác động của gamma (RBF kernel)")
    fig_g.tight_layout()
    fig_g
    return Xg, Z, ax, axs_g, fig_g, g, h, rng_g, svm_g, xx_, yg, yy_


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Bài toán thực tế — Phân loại ung thư vú với SVM
        """
    )
    return


@app.cell
def __():
    from sklearn.datasets import load_breast_cancer
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.metrics import classification_report
    return (
        GridSearchCV,
        StandardScaler,
        classification_report,
        load_breast_cancer,
        train_test_split,
    )


@app.cell
def __(
    SVC,
    StandardScaler,
    classification_report,
    load_breast_cancer,
    train_test_split,
):
    data = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(
        data.data, data.target, test_size=0.2,
        random_state=42, stratify=data.target,
    )
    sc = StandardScaler().fit(Xtr)  # ⚠️ bắt buộc scale với SVM!
    Xtr_s = sc.transform(Xtr)
    Xte_s = sc.transform(Xte)

    svm_bc = SVC(kernel="rbf", C=1, gamma="scale").fit(Xtr_s, ytr)
    print(f"Test accuracy: {svm_bc.score(Xte_s, yte):.4f}")
    print(classification_report(
        yte, svm_bc.predict(Xte_s), target_names=data.target_names,
    ))
    return Xte, Xte_s, Xtr, Xtr_s, data, sc, svm_bc, yte, ytr


@app.cell
def __(mo):
    mo.md("## 5️⃣ Tinh chỉnh hyperparameter với GridSearchCV")
    return


@app.cell
def __(GridSearchCV, SVC, Xte_s, Xtr_s, yte, ytr):
    param_grid = {
        "C":     [0.1, 1, 10, 100],
        "gamma": ["scale", 0.001, 0.01, 0.1, 1],
    }
    grid = GridSearchCV(
        SVC(kernel="rbf"), param_grid,
        cv=5, n_jobs=-1, scoring="accuracy",
    )
    grid.fit(Xtr_s, ytr)
    print("Best params:", grid.best_params_)
    print("Best CV   :", round(grid.best_score_, 4))
    print("Test       :", round(grid.score(Xte_s, yte), 4))
    return grid, param_grid


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ SVM cho bài toán hồi quy (SVR)

        SVR đảo ngược ý tưởng: dùng `epsilon-tube` — bỏ qua điểm nằm trong vùng `±ε`,
        chỉ phạt khi vượt ra ngoài.
        """
    )
    return


@app.cell
def __(np, plt):
    from sklearn.svm import SVR

    rng_r = np.random.default_rng(0)
    x_r = np.linspace(0, 5, 80)
    y_r = np.sin(x_r) + rng_r.normal(0, 0.2, 80)

    fig_r, ax_r = plt.subplots(figsize=(7, 4))
    ax_r.scatter(x_r, y_r, alpha=0.6, label="data")
    x_grid = np.linspace(0, 5, 200).reshape(-1, 1)
    for kk, color in zip(["linear", "poly", "rbf"], ["green", "orange", "red"]):
        svr = SVR(kernel=kk, C=10, gamma="scale", degree=3).fit(
            x_r.reshape(-1, 1), y_r
        )
        ax_r.plot(x_grid, svr.predict(x_grid), color=color, label=kk)
    ax_r.legend()
    ax_r.set_title("SVR với 3 kernel")
    fig_r
    return SVR, ax_r, color, fig_r, kk, rng_r, svr, x_grid, x_r, y_r


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Mẹo dùng SVM trong thực tế

        1. **Luôn scale dữ liệu** (StandardScaler) — SVM dựa trên khoảng cách.
        2. Bắt đầu với `kernel='rbf'`, `C=1`, `gamma='scale'`.
        3. Nếu nhiều feature (vd: text 10k+ chiều) → dùng `kernel='linear'`, nhanh hơn nhiều.
        4. Tập >100k mẫu → cân nhắc `LinearSVC` hoặc `SGDClassifier(loss='hinge')`.
        5. SVM **không cho xác suất tự nhiên** — set `probability=True` (nhưng chậm hơn).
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
        Trên `make_moons(noise=0.3)`, so sánh accuracy của `kernel='linear'`,
        `'poly'` (degree 2, 3), và `'rbf'`. Loại nào tốt nhất?

        ### Bài 2
        Trên breast cancer scaled, vẽ heatmap accuracy theo `(C, gamma)`. Bạn thấy gì?

        ### Bài 3
        Trên `digits` (1797 ảnh chữ số): SVM RBF cho test accuracy bao nhiêu?
        Có cao hơn KNN/RandomForest không?

        ### Bài 4
        Khi `probability=True`, SVM trả về `predict_proba`. Hãy vẽ ROC curve cho
        SVM trên breast cancer và so sánh AUC với LogisticRegression.
        """
    )
    return


@app.cell
def __(SVC, StandardScaler, train_test_split):
    # ========== BÀI 1 ==========
    from sklearn.datasets import make_moons
    Xm, ym = make_moons(n_samples=400, noise=0.3, random_state=0)
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(
        Xm, ym, test_size=0.3, random_state=42
    )
    sc_m = StandardScaler().fit(Xm_tr)
    Xm_tr_s = sc_m.transform(Xm_tr)
    Xm_te_s = sc_m.transform(Xm_te)

    print("kernel       | accuracy")
    for spec in [("linear", {}), ("poly", {"degree": 2}),
                 ("poly", {"degree": 3}), ("rbf", {})]:
        kk_, kw = spec
        svm_b1 = SVC(kernel=kk_, C=1, gamma="scale", **kw).fit(Xm_tr_s, ym_tr)
        name = f"{kk_}{kw if kw else ''}"
        print(f"{name:12s} | {svm_b1.score(Xm_te_s, ym_te):.4f}")
    return (
        Xm,
        Xm_te,
        Xm_te_s,
        Xm_tr,
        Xm_tr_s,
        kk_,
        kw,
        make_moons,
        name,
        sc_m,
        spec,
        svm_b1,
        ym,
        ym_te,
        ym_tr,
    )


@app.cell
def __(SVC, Xtr_s, np, plt, sns, ytr):
    # ========== BÀI 2 ==========
    from sklearn.model_selection import cross_val_score
    Cs = [0.01, 0.1, 1, 10, 100]
    gammas = [0.001, 0.01, 0.1, 1, 10]
    grid_acc = np.zeros((len(Cs), len(gammas)))
    for i, C_ in enumerate(Cs):
        for j, g_ in enumerate(gammas):
            svm_b2 = SVC(kernel="rbf", C=C_, gamma=g_)
            grid_acc[i, j] = cross_val_score(
                svm_b2, Xtr_s, ytr, cv=5, n_jobs=-1
            ).mean()

    fig_b2, ax_b2 = plt.subplots(figsize=(6, 4))
    sns.heatmap(grid_acc, annot=True, fmt=".3f", cmap="viridis",
                xticklabels=gammas, yticklabels=Cs, ax=ax_b2)
    ax_b2.set_xlabel("gamma")
    ax_b2.set_ylabel("C")
    ax_b2.set_title("CV accuracy theo (C, gamma)")
    fig_b2
    return C_, Cs, ax_b2, cross_val_score, fig_b2, g_, gammas, grid_acc, i, j, svm_b2


@app.cell
def __(SVC, StandardScaler, train_test_split):
    # ========== BÀI 3 ==========
    from sklearn.datasets import load_digits
    dg = load_digits()
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(
        dg.data, dg.target, test_size=0.2, random_state=42
    )
    sc_d = StandardScaler().fit(Xd_tr)
    svm_d = SVC(kernel="rbf", C=10, gamma="scale").fit(
        sc_d.transform(Xd_tr), yd_tr
    )
    print(f"SVM RBF on digits: {svm_d.score(sc_d.transform(Xd_te), yd_te):.4f}")
    return Xd_te, Xd_tr, dg, load_digits, sc_d, svm_d, yd_te, yd_tr


@app.cell
def __(SVC, Xte_s, Xtr_s, plt, yte, ytr):
    # ========== BÀI 4 ==========
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_curve, roc_auc_score

    svm_p = SVC(kernel="rbf", C=1, probability=True).fit(Xtr_s, ytr)
    lr_p = LogisticRegression(max_iter=2000).fit(Xtr_s, ytr)

    fig_b4, ax_b4 = plt.subplots(figsize=(5.5, 5))
    for name_, m_ in [("SVM-RBF", svm_p), ("LogReg", lr_p)]:
        proba = m_.predict_proba(Xte_s)[:, 1]
        fpr, tpr, _ = roc_curve(yte, proba)
        auc = roc_auc_score(yte, proba)
        ax_b4.plot(fpr, tpr, label=f"{name_} AUC={auc:.3f}")
    ax_b4.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_b4.set_xlabel("FPR")
    ax_b4.set_ylabel("TPR")
    ax_b4.set_title("ROC: SVM vs LogReg")
    ax_b4.legend()
    fig_b4
    return (
        LogisticRegression,
        auc,
        ax_b4,
        fig_b4,
        fpr,
        lr_p,
        m_,
        name_,
        proba,
        roc_auc_score,
        roc_curve,
        svm_p,
        tpr,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - SVM tìm hyperplane có margin lớn nhất; chỉ support vectors mới ảnh hưởng kết quả.
        - **Kernel trick** = vũ khí chính: linear cho text, RBF cho phần lớn bài toán phi tuyến.
        - Hai siêu tham số quan trọng: **C** (điều chỉnh chấp nhận lỗi), **gamma** (độ "nhọn" của RBF).
        - Luôn **scale dữ liệu**. Tránh dùng với tập rất lớn.
        - Bước tiếp theo: **Naive Bayes** — mô hình xác suất đơn giản nhưng cực hiệu quả với text.
        """
    )
    return


if __name__ == "__main__":
    app.run()
