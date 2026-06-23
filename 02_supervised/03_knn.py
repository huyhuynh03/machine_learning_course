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
        # 📗 Bài 2.3 — K-Nearest Neighbors (KNN)

        ## 🎯 Mục tiêu
        - Hiểu trực giác **"hỏi hàng xóm"** của KNN.
        - Phân biệt các metric khoảng cách: Euclidean, Manhattan, Cosine.
        - Hiểu vì sao **scaling** là bắt buộc với KNN.
        - Tránh hai bẫy: chọn `k` sai và **lời nguyền chiều cao** (curse of dimensionality).

        ## 📐 KNN trong 1 câu
        > Để dự đoán nhãn cho một điểm mới, hãy nhìn `k` điểm gần nó nhất trong tập train,
        > rồi **bỏ phiếu đa số** (phân loại) hoặc **lấy trung bình** (hồi quy).
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Đặc điểm của KNN

        - **Lazy learning**: không có bước "training" thật sự, chỉ lưu lại toàn bộ tập train.
        - **Non-parametric**: không giả định phân phối dữ liệu.
        - **Instance-based**: mọi quyết định đều dựa trên các điểm cụ thể.

        ### Ưu điểm
        - Cực kỳ đơn giản, dễ giải thích.
        - Boundary có thể rất phức tạp (phi tuyến) mà không cần code thêm.
        - Tốt cho dữ liệu nhỏ với cấu trúc cục bộ rõ ràng.

        ### Nhược điểm
        - **Predict chậm** với tập lớn (phải tính khoảng cách đến mọi điểm train).
        - Tốn bộ nhớ (lưu toàn bộ data).
        - **Cực kỳ nhạy với scale** của feature.
        - Không hoạt động tốt khi nhiều chiều (curse of dimensionality).
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Các metric khoảng cách

        Cho hai vector $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$:

        - **Euclidean (L2)**: $\sqrt{\sum (a_i - b_i)^2}$ — mặc định, dùng trong hầu hết trường hợp.
        - **Manhattan (L1)**: $\sum |a_i - b_i|$ — robust với outlier hơn.
        - **Minkowski**: tổng quát hoá $(\sum |a_i-b_i|^p)^{1/p}$.
        - **Cosine**: 1 − cos(angle) — hữu ích cho text/embedding (chỉ quan tâm hướng).
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 3️⃣ Tự cài KNN bằng NumPy")
    return


@app.cell
def __(np):
    class KNNFromScratch:
        def __init__(self, k=5):
            self.k = k

        def fit(self, X, y):
            self.X_train = np.asarray(X, dtype=float)
            self.y_train = np.asarray(y)
            return self

        def _predict_one(self, x):
            # Tính khoảng cách Euclidean tới mọi điểm train
            dists = np.linalg.norm(self.X_train - x, axis=1)
            # Lấy chỉ số của k điểm gần nhất
            idx = np.argpartition(dists, self.k)[: self.k]
            neighbors = self.y_train[idx]
            # Bỏ phiếu đa số
            values, counts = np.unique(neighbors, return_counts=True)
            return values[counts.argmax()]

        def predict(self, X):
            X = np.asarray(X, dtype=float)
            return np.array([self._predict_one(x) for x in X])

        def score(self, X, y):
            return float((self.predict(X) == y).mean())
    return (KNNFromScratch,)


@app.cell
def __(KNNFromScratch, np):
    # Test nhanh
    rng = np.random.default_rng(0)
    Xa = rng.normal([0, 0], 1, (50, 2))
    Xb = rng.normal([4, 4], 1, (50, 2))
    X_demo = np.vstack([Xa, Xb])
    y_demo = np.hstack([np.zeros(50), np.ones(50)])

    knn = KNNFromScratch(k=5).fit(X_demo, y_demo)
    print("Accuracy trên tập train:", knn.score(X_demo, y_demo))
    print("Dự đoán điểm (0,0):", int(knn.predict([[0, 0]])[0]))
    print("Dự đoán điểm (4,4):", int(knn.predict([[4, 4]])[0]))
    return X_demo, Xa, Xb, knn, rng, y_demo


@app.cell
def __(mo):
    mo.md("## 4️⃣ Vẽ Decision Boundary — Cảm nhận k thay đổi")
    return


@app.cell
def __(np, plt):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.datasets import make_moons

    Xm, ym = make_moons(n_samples=200, noise=0.25, random_state=0)

    fig_db, axs_db = plt.subplots(1, 3, figsize=(15, 4))
    for ax, k in zip(axs_db, [1, 5, 50]):
        m = KNeighborsClassifier(n_neighbors=k).fit(Xm, ym)

        h = 0.02
        x_min, x_max = Xm[:, 0].min() - 0.5, Xm[:, 0].max() + 0.5
        y_min, y_max = Xm[:, 1].min() - 0.5, Xm[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        Z = m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

        ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
        ax.scatter(Xm[:, 0], Xm[:, 1], c=ym, cmap="coolwarm", edgecolors="k", s=30)
        ax.set_title(f"k = {k}")
    fig_db.suptitle("Decision Boundary thay đổi theo k")
    fig_db.tight_layout()
    fig_db
    return (
        KNeighborsClassifier,
        Xm,
        Z,
        axs_db,
        fig_db,
        h,
        k,
        m,
        make_moons,
        x_max,
        x_min,
        xx,
        y_max,
        y_min,
        ym,
        yy,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        Quan sát:
        - **k=1**: boundary rất lằng nhằng, **overfit**, mọi điểm nhiễu đều ảnh hưởng.
        - **k=5**: boundary mượt hơn, cân bằng tốt.
        - **k=50**: boundary quá mượt, **underfit**, mất chi tiết.

        ⚖️ Quy tắc tay:
        - Bắt đầu với `k = √n` (n là số mẫu train).
        - Chọn `k` lẻ để tránh hoà phiếu.
        - Dùng cross-validation để tinh chỉnh.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 5️⃣ Vì sao SCALING là bắt buộc?")
    return


@app.cell
def __(KNeighborsClassifier, np):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    # Tạo dữ liệu cố tình khác scale: cột 1 là [0, 1], cột 2 là [0, 10000]
    rng_s = np.random.default_rng(0)
    n = 200
    Xs = np.c_[
        rng_s.uniform(0, 1, n),
        rng_s.uniform(0, 10000, n),
    ]
    # Nhãn phụ thuộc cột 1 (giá trị nhỏ nhưng thông tin nằm ở đây!)
    ys = (Xs[:, 0] > 0.5).astype(int)

    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
        Xs, ys, test_size=0.3, random_state=42
    )

    # KHÔNG scale
    knn_no = KNeighborsClassifier(n_neighbors=5).fit(Xs_tr, ys_tr)
    print(f"Không scale: acc = {knn_no.score(Xs_te, ys_te):.4f}")

    # CÓ scale
    sc = StandardScaler().fit(Xs_tr)
    knn_sc = KNeighborsClassifier(n_neighbors=5).fit(sc.transform(Xs_tr), ys_tr)
    print(f"Có scale  : acc = {knn_sc.score(sc.transform(Xs_te), ys_te):.4f}")
    return (
        StandardScaler,
        Xs,
        Xs_te,
        Xs_tr,
        knn_no,
        knn_sc,
        n,
        rng_s,
        sc,
        train_test_split,
        ys,
        ys_te,
        ys_tr,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        Cột 2 lớn hơn cột 1 hàng nghìn lần → khoảng cách Euclidean **chỉ phụ thuộc cột 2**,
        cột 1 (chứa thông tin thật) bị **vô hiệu hoá**. Kết quả: KNN đoán mò.

        **Luôn dùng `StandardScaler` hoặc `MinMaxScaler` trước khi fit KNN.**
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 6️⃣ Bài toán thực tế — Phân loại Iris")
    return


@app.cell
def __(
    KNeighborsClassifier,
    StandardScaler,
    train_test_split,
):
    from sklearn.datasets import load_iris
    from sklearn.metrics import classification_report

    iris = load_iris(as_frame=True)
    Xi = iris.data
    yi = iris.target

    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(
        Xi, yi, test_size=0.2, stratify=yi, random_state=42
    )
    sc_i = StandardScaler().fit(Xi_tr)

    knn_i = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(
        sc_i.transform(Xi_tr), yi_tr
    )
    pred_i = knn_i.predict(sc_i.transform(Xi_te))
    print(f"Accuracy: {knn_i.score(sc_i.transform(Xi_te), yi_te):.4f}")
    print(classification_report(yi_te, pred_i, target_names=iris.target_names))
    return (
        Xi,
        Xi_te,
        Xi_tr,
        classification_report,
        iris,
        knn_i,
        load_iris,
        pred_i,
        sc_i,
        yi,
        yi_te,
        yi_tr,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Hai trọng số cho hàng xóm

        - `weights="uniform"` (mặc định): tất cả hàng xóm có phiếu bằng nhau.
        - `weights="distance"`: hàng xóm gần hơn có **phiếu nặng hơn** (1/d).

        Quy tắc: với `k` lớn, `weights="distance"` thường tốt hơn.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 8️⃣ KNN cho bài toán hồi quy

        Cùng ý tưởng: predict = trung bình `y` của k hàng xóm.
        """
    )
    return


@app.cell
def __(np, plt):
    from sklearn.neighbors import KNeighborsRegressor

    rng_r = np.random.default_rng(0)
    x_r = np.sort(rng_r.uniform(0, 5, 80))
    y_r = np.sin(x_r) + rng_r.normal(0, 0.2, len(x_r))

    fig_r, ax_r = plt.subplots(1, 2, figsize=(12, 4))
    x_grid = np.linspace(0, 5, 200).reshape(-1, 1)

    for ax, k in zip(ax_r, [1, 10]):
        m_ = KNeighborsRegressor(n_neighbors=k).fit(x_r.reshape(-1, 1), y_r)
        ax.scatter(x_r, y_r, alpha=0.6, s=20, label="data")
        ax.plot(x_grid, m_.predict(x_grid), color="red", label=f"KNN k={k}")
        ax.set_title(f"KNN regression, k={k}")
        ax.legend()
    fig_r.tight_layout()
    fig_r
    return KNeighborsRegressor, ax, ax_r, fig_r, k, m_, rng_r, x_grid, x_r, y_r


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 9️⃣ Curse of Dimensionality — lời nguyền chiều cao

        Khi số chiều `d` tăng, **mọi điểm trở nên xa nhau**. Khoảng cách giữa
        điểm gần nhất và xa nhất gần như bằng nhau → khái niệm "hàng xóm gần" mất ý nghĩa.

        Hệ quả: KNN **kém hiệu quả** với `d > 20–30`.
        Giải pháp:
        - Giảm chiều bằng PCA / feature selection.
        - Chuyển sang mô hình khác (Random Forest, Gradient Boosting).
        """
    )
    return


@app.cell
def __(np, plt):
    rng_d = np.random.default_rng(0)
    dims = [2, 5, 10, 50, 200, 1000]
    ratios = []
    for d_ in dims:
        pts = rng_d.normal(size=(500, d_))
        dists = np.linalg.norm(pts - pts[0], axis=1)[1:]
        ratios.append(dists.min() / dists.max())

    fig_c, ax_c = plt.subplots(figsize=(7, 3.5))
    ax_c.plot(dims, ratios, "o-")
    ax_c.set_xscale("log")
    ax_c.set_xlabel("Số chiều")
    ax_c.set_ylabel("dist_min / dist_max")
    ax_c.set_title("Khi chiều tăng, tỷ lệ này → 1 → 'hàng xóm gần' không còn ý nghĩa")
    fig_c
    return ax_c, d_, dims, dists, fig_c, pts, ratios, rng_d


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        ### Bài 1
        Dùng `make_moons(n_samples=300, noise=0.3)`, vẽ accuracy trên test khi `k`
        chạy từ 1 → 50. `k` tốt nhất ở đâu?

        ### Bài 2
        So sánh `weights="uniform"` vs `weights="distance"` trên dataset breast_cancer.
        Tham số nào tốt hơn?

        ### Bài 3
        Trên dataset digits (1797 mẫu × 64 đặc trưng), thử KNN. Sau đó áp dụng PCA
        giảm xuống 10 chiều rồi thử lại. So sánh **accuracy** và **thời gian predict**.

        ### Bài 4
        Áp dụng `KNeighborsRegressor` lên California Housing (đã thấy ở bài hồi quy).
        So với LinearRegression — bên nào tốt hơn?
        """
    )
    return


@app.cell
def __(KNeighborsClassifier, StandardScaler, make_moons, plt, train_test_split):
    # ========== BÀI 1 ==========
    Xb1, yb1 = make_moons(n_samples=300, noise=0.3, random_state=0)
    Xb1_tr, Xb1_te, yb1_tr, yb1_te = train_test_split(
        Xb1, yb1, test_size=0.3, random_state=42
    )
    sc_b1 = StandardScaler().fit(Xb1_tr)

    ks = list(range(1, 51))
    accs = []
    for kk in ks:
        knn_b1 = KNeighborsClassifier(n_neighbors=kk).fit(
            sc_b1.transform(Xb1_tr), yb1_tr
        )
        accs.append(knn_b1.score(sc_b1.transform(Xb1_te), yb1_te))

    fig_b1, ax_b1 = plt.subplots(figsize=(7, 3.5))
    ax_b1.plot(ks, accs, "-o", markersize=3)
    ax_b1.set_xlabel("k")
    ax_b1.set_ylabel("test accuracy")
    ax_b1.set_title(f"Best k = {ks[int(__import__('numpy').argmax(accs))]}")
    fig_b1
    return Xb1, Xb1_te, Xb1_tr, accs, ax_b1, fig_b1, kk, knn_b1, ks, sc_b1, yb1, yb1_te, yb1_tr


@app.cell
def __(KNeighborsClassifier, StandardScaler, train_test_split):
    # ========== BÀI 2 ==========
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer()
    Xb2_tr, Xb2_te, yb2_tr, yb2_te = train_test_split(
        bc.data, bc.target, test_size=0.2, random_state=42, stratify=bc.target,
    )
    sc_b2 = StandardScaler().fit(Xb2_tr)

    for w in ["uniform", "distance"]:
        m_b2 = KNeighborsClassifier(n_neighbors=10, weights=w).fit(
            sc_b2.transform(Xb2_tr), yb2_tr
        )
        print(f"weights={w:9s} → acc = {m_b2.score(sc_b2.transform(Xb2_te), yb2_te):.4f}")
    return Xb2_te, Xb2_tr, bc, load_breast_cancer, m_b2, sc_b2, w, yb2_te, yb2_tr


@app.cell
def __(KNeighborsClassifier, StandardScaler, train_test_split):
    # ========== BÀI 3 ==========
    import time
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA

    dg = load_digits()
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(
        dg.data, dg.target, test_size=0.2, random_state=42
    )
    sc_d = StandardScaler().fit(Xd_tr)

    knn_full = KNeighborsClassifier(n_neighbors=5).fit(sc_d.transform(Xd_tr), yd_tr)
    t0 = time.time()
    acc_full = knn_full.score(sc_d.transform(Xd_te), yd_te)
    t_full = time.time() - t0

    pca = PCA(n_components=10).fit(sc_d.transform(Xd_tr))
    knn_pca = KNeighborsClassifier(n_neighbors=5).fit(
        pca.transform(sc_d.transform(Xd_tr)), yd_tr
    )
    t0 = time.time()
    acc_pca = knn_pca.score(pca.transform(sc_d.transform(Xd_te)), yd_te)
    t_pca = time.time() - t0

    print(f"64 chiều  : acc={acc_full:.4f}, time predict={t_full*1000:.1f} ms")
    print(f"10 chiều  : acc={acc_pca:.4f}, time predict={t_pca*1000:.1f} ms")
    return (
        PCA,
        Xd_te,
        Xd_tr,
        acc_full,
        acc_pca,
        dg,
        knn_full,
        knn_pca,
        load_digits,
        pca,
        sc_d,
        t0,
        t_full,
        t_pca,
        time,
        yd_te,
        yd_tr,
    )


@app.cell
def __(KNeighborsRegressor, StandardScaler, train_test_split):
    # ========== BÀI 4 ==========
    from sklearn.datasets import fetch_california_housing
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    cal = fetch_california_housing(as_frame=True)
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        cal.data, cal.target, test_size=0.2, random_state=42
    )
    sc_c = StandardScaler().fit(Xc_tr)

    lr_c = LinearRegression().fit(sc_c.transform(Xc_tr), yc_tr)
    knn_c = KNeighborsRegressor(n_neighbors=10).fit(sc_c.transform(Xc_tr), yc_tr)

    print(f"LinearReg R² = {r2_score(yc_te, lr_c.predict(sc_c.transform(Xc_te))):.4f}")
    print(f"KNN(10)   R² = {r2_score(yc_te, knn_c.predict(sc_c.transform(Xc_te))):.4f}")
    return (
        Xc_te,
        Xc_tr,
        cal,
        fetch_california_housing,
        knn_c,
        lr_c,
        r2_score,
        sc_c,
        yc_te,
        yc_tr,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - KNN đơn giản đến mức tự cài 30 dòng nhưng hiệu quả bất ngờ với dữ liệu nhỏ.
        - **Bắt buộc scale dữ liệu** trước khi dùng.
        - `k` nhỏ → overfit, `k` lớn → underfit. Dùng cross-validation.
        - Tránh dùng KNN khi: tập rất lớn, nhiều chiều, cần predict nhanh.
        - Bước tiếp theo: **Decision Tree & Random Forest** — mô hình cây.
        """
    )
    return


if __name__ == "__main__":
    app.run()
