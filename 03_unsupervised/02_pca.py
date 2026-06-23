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
        # 📙 Bài 3.2 — PCA (Principal Component Analysis)

        ## 🎯 Mục tiêu
        - Hiểu trực giác **giảm chiều** mà giữ tối đa thông tin (variance).
        - Nắm thuật toán PCA qua **eigen-decomposition** của ma trận hiệp phương sai.
        - Đọc và sử dụng **explained variance ratio**.
        - Ứng dụng PCA cho: trực quan hoá, nén dữ liệu, tăng tốc mô hình.

        ## 📐 Khi nào dùng PCA?
        - **Trực quan hoá** dữ liệu nhiều chiều xuống 2D/3D.
        - **Tăng tốc** mô hình ML (KNN, SVM trên tập có nhiều feature).
        - **Khử nhiễu** (giữ thành phần chính, vứt nhiễu nhỏ).
        - **Khử đa cộng tuyến** (multicollinearity) trong hồi quy.

        ⚠️ **Không dùng PCA khi**: cần giải thích từng feature gốc, hoặc
        feature có nghĩa nghiệp vụ riêng biệt.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Trực giác hình học

        Tưởng tượng dữ liệu 2D có dạng "elip nghiêng". Có 1 hướng dữ liệu **biến thiên nhiều nhất**
        (trục dài của elip) và 1 hướng vuông góc với nó (trục ngắn).

        - **Principal Component 1 (PC1)**: hướng có variance lớn nhất.
        - **Principal Component 2 (PC2)**: hướng vuông góc với PC1, có variance lớn nhì.
        - ... và cứ thế cho không gian d chiều, ta có d PCs.

        **PCA = phép quay** sao cho các trục mới căn theo hướng variance.
        Sau đó, ta giữ lại `k` trục đầu (PC1, PC2, ..., PCk) và bỏ phần còn lại.
        """
    )
    return


@app.cell
def __(np, plt):
    rng = np.random.default_rng(0)
    # Sinh dữ liệu nghiêng
    n = 300
    X_raw = rng.normal(0, 1, (n, 2))
    R = np.array([[np.cos(0.6), -np.sin(0.6)],
                  [np.sin(0.6),  np.cos(0.6)]])
    X = (X_raw @ np.diag([3, 0.7])) @ R.T

    # Tự tính PCs bằng SVD
    Xc = X - X.mean(axis=0)
    cov = np.cov(Xc, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(X[:, 0], X[:, 1], alpha=0.4, s=15)
    for i, (val, vec) in enumerate(zip(eigvals, eigvecs.T)):
        ax.arrow(0, 0, vec[0] * np.sqrt(val) * 2, vec[1] * np.sqrt(val) * 2,
                 head_width=0.1, color="red", linewidth=2,
                 length_includes_head=True)
        ax.annotate(f"PC{i+1}",
                    xy=(vec[0] * np.sqrt(val) * 2.2,
                        vec[1] * np.sqrt(val) * 2.2),
                    color="red", fontweight="bold")
    ax.set_aspect("equal")
    ax.set_title("PCA tìm trục biến thiên lớn nhất")
    fig
    return X, X_raw, Xc, ax, cov, eigvals, eigvecs, fig, i, n, order, rng, val, vec, R


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Toán học của PCA

        Cho dữ liệu **đã trừ trung bình** (mean-centered) $\mathbf{X} \in \mathbb{R}^{m \times n}$:

        1. Tính ma trận hiệp phương sai:
           $$ \mathbf{C} = \frac{1}{m-1} \mathbf{X}^\top \mathbf{X} $$

        2. **Eigen-decomposition** $\mathbf{C} = \mathbf{V} \boldsymbol{\Lambda} \mathbf{V}^\top$:
           - Cột của $\mathbf{V}$ = các vector riêng = các principal components.
           - $\lambda_i$ = phương sai dọc theo PC i.

        3. Sắp xếp $\lambda_i$ giảm dần, lấy $k$ vector riêng đầu tiên thành ma trận
           $\mathbf{W}_k$.

        4. Chiếu dữ liệu xuống không gian k chiều:
           $$ \mathbf{Z} = \mathbf{X} \mathbf{W}_k $$

        ### Explained Variance Ratio
        Tỷ lệ phương sai mà PC i giải thích được:
        $$ \text{EVR}_i = \frac{\lambda_i}{\sum_j \lambda_j} $$

        ⚠️ **Bắt buộc scale dữ liệu** trước khi PCA, nếu không cột có scale lớn sẽ "đè"
        các cột nhỏ, dù feature nhỏ có thể là feature quan trọng.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 3️⃣ Tự cài PCA bằng NumPy")
    return


@app.cell
def __(np):
    class PCAFromScratch:
        def __init__(self, n_components):
            self.n_components = n_components

        def fit(self, X):
            X = np.asarray(X, dtype=float)
            self.mean_ = X.mean(axis=0)
            Xc = X - self.mean_
            # Dùng SVD vì ổn định hơn eigh
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            self.components_ = Vt[: self.n_components]      # (k, d)
            self.explained_variance_ = (S ** 2) / (len(X) - 1)
            total_var = self.explained_variance_.sum()
            self.explained_variance_ratio_ = (
                self.explained_variance_[: self.n_components] / total_var
            )
            return self

        def transform(self, X):
            return (X - self.mean_) @ self.components_.T

        def fit_transform(self, X):
            return self.fit(X).transform(X)

        def inverse_transform(self, Z):
            return Z @ self.components_ + self.mean_
    return (PCAFromScratch,)


@app.cell
def __(PCAFromScratch, X):
    pca_self = PCAFromScratch(n_components=2).fit(X)
    print("Mean:           ", pca_self.mean_.round(3))
    print("Components:\n",   pca_self.components_.round(3))
    print("Variance ratio :", pca_self.explained_variance_ratio_.round(3))
    return (pca_self,)


@app.cell
def __(mo):
    mo.md("## 4️⃣ PCA với scikit-learn")
    return


@app.cell
def __():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    return PCA, StandardScaler


@app.cell
def __(PCA, StandardScaler):
    # Ví dụ: tập digits 64 chiều → 2 chiều để vẽ
    from sklearn.datasets import load_digits
    digits = load_digits()
    X_d = digits.data
    y_d = digits.target

    sc = StandardScaler().fit(X_d)
    X_d_s = sc.transform(X_d)

    pca2 = PCA(n_components=2).fit(X_d_s)
    Z2 = pca2.transform(X_d_s)
    print(f"Variance giải thích: {pca2.explained_variance_ratio_.sum():.2%}")
    print(f"  PC1: {pca2.explained_variance_ratio_[0]:.2%}")
    print(f"  PC2: {pca2.explained_variance_ratio_[1]:.2%}")
    return X_d, X_d_s, Z2, digits, load_digits, pca2, sc, y_d


@app.cell
def __(Z2, plt, y_d):
    fig_d, ax_d = plt.subplots(figsize=(8, 6))
    sc_d = ax_d.scatter(Z2[:, 0], Z2[:, 1], c=y_d, cmap="tab10",
                        alpha=0.7, s=15)
    ax_d.set_xlabel("PC1")
    ax_d.set_ylabel("PC2")
    ax_d.set_title("Digits (64D → 2D bằng PCA)")
    plt.colorbar(sc_d, ax=ax_d, label="digit")
    fig_d
    return ax_d, fig_d, sc_d


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Chọn số chiều — Cumulative Explained Variance

        Một quy tắc phổ biến: chọn k sao cho **giữ được ~90–95% variance**.
        """
    )
    return


@app.cell
def __(PCA, X_d_s, np, plt):
    pca_full = PCA().fit(X_d_s)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)

    fig_cv, ax_cv = plt.subplots(figsize=(7, 3.5))
    ax_cv.plot(np.arange(1, len(cumvar) + 1), cumvar, "-o", markersize=3)
    ax_cv.axhline(0.95, color="red", linestyle="--",
                  label="95% variance")
    n95 = int((cumvar >= 0.95).argmax() + 1)
    ax_cv.axvline(n95, color="red", linestyle=":", alpha=0.5)
    ax_cv.set_xlabel("Số PCs")
    ax_cv.set_ylabel("Cumulative variance")
    ax_cv.set_title(f"Cần {n95} PCs để giữ 95% variance")
    ax_cv.legend()
    fig_cv
    return ax_cv, cumvar, fig_cv, n95, pca_full


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Tăng tốc mô hình ML bằng PCA

        Test trên KNN: 64 chiều vs 30 chiều.
        """
    )
    return


@app.cell
def __(
    PCA,
    StandardScaler,
    X_d,
    y_d,
):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import train_test_split
    import time

    Xtr, Xte, ytr, yte = train_test_split(
        X_d, y_d, test_size=0.2, random_state=42, stratify=y_d,
    )
    sc_d2 = StandardScaler().fit(Xtr)
    Xtr_s2 = sc_d2.transform(Xtr)
    Xte_s2 = sc_d2.transform(Xte)

    # Không PCA
    t0 = time.time()
    knn_full = KNeighborsClassifier(n_neighbors=5).fit(Xtr_s2, ytr)
    acc_full = knn_full.score(Xte_s2, yte)
    t_full = time.time() - t0

    # PCA giữ 95% variance
    pca_red = PCA(n_components=0.95).fit(Xtr_s2)
    Xtr_p = pca_red.transform(Xtr_s2)
    Xte_p = pca_red.transform(Xte_s2)

    t0 = time.time()
    knn_pca = KNeighborsClassifier(n_neighbors=5).fit(Xtr_p, ytr)
    acc_pca = knn_pca.score(Xte_p, yte)
    t_pca = time.time() - t0

    print(f"Original  ({Xtr_s2.shape[1]} chiều): acc={acc_full:.4f}, time={t_full*1000:.1f}ms")
    print(f"PCA       ({Xtr_p.shape[1]} chiều): acc={acc_pca:.4f}, time={t_pca*1000:.1f}ms")
    return (
        KNeighborsClassifier,
        Xte,
        Xte_p,
        Xte_s2,
        Xtr,
        Xtr_p,
        Xtr_s2,
        acc_full,
        acc_pca,
        knn_full,
        knn_pca,
        pca_red,
        sc_d2,
        t0,
        t_full,
        t_pca,
        time,
        train_test_split,
        yte,
        ytr,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Tái tạo dữ liệu — đo "tổn hao" thông tin

        Sau khi chiếu xuống `k` chiều rồi chiếu ngược lại không gian gốc, ta được
        bản "lossy" của dữ liệu. So sánh với gốc → thấy thông tin mất bao nhiêu.
        """
    )
    return


@app.cell
def __(PCA, StandardScaler, X_d, plt, y_d):
    sc_r = StandardScaler().fit(X_d)
    X_d_sr = sc_r.transform(X_d)

    fig_r, axs_r = plt.subplots(2, 5, figsize=(12, 5))

    # Ảnh gốc (hàng trên)
    for i in range(5):
        axs_r[0, i].imshow(X_d[i].reshape(8, 8), cmap="gray")
        axs_r[0, i].axis("off")
        axs_r[0, i].set_title(f"Gốc: {y_d[i]}")

    # Ảnh tái tạo từ 10 PC (hàng dưới)
    pca_r = PCA(n_components=10).fit(X_d_sr)
    X_recon_s = pca_r.inverse_transform(pca_r.transform(X_d_sr))
    X_recon = sc_r.inverse_transform(X_recon_s)
    for i in range(5):
        axs_r[1, i].imshow(X_recon[i].reshape(8, 8), cmap="gray")
        axs_r[1, i].axis("off")
        axs_r[1, i].set_title("10 PCs")

    fig_r.tight_layout()
    fig_r
    return X_d_sr, X_recon, X_recon_s, axs_r, fig_r, i, pca_r, sc_r


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 8️⃣ Mẹo & Cảnh báo

        ### ✅ Tip
        - **Luôn StandardScaler trước PCA**.
        - Truyền `n_components=0.95` để sklearn tự chọn k giữ 95% variance.
        - Nếu cần mô hình có thể giải thích → đừng dùng PCA.

        ### ⚠️ Cảnh báo
        - PCA giả định **quan hệ tuyến tính**. Cụm phi tuyến → dùng `KernelPCA`, t-SNE, UMAP.
        - PCA với feature **outlier nặng** sẽ lệch. Cân nhắc `RobustScaler`.
        - PC không có ý nghĩa nghiệp vụ trực tiếp — chúng là tổ hợp tuyến tính của feature gốc.

        ### Các phương pháp giảm chiều khác
        | Phương pháp | Khi nào dùng |
        |---|---|
        | **PCA** | Tuyến tính, nhanh, baseline |
        | **KernelPCA** | Phi tuyến (dùng kernel như SVM) |
        | **t-SNE** | Trực quan hoá, không dùng cho ML pipeline |
        | **UMAP** | Như t-SNE nhưng nhanh hơn, ổn định hơn |
        | **LDA** | Có giám sát, tách lớp tốt |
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
        Trên tập iris (4 chiều), giảm xuống 2 chiều bằng PCA. Vẽ scatter, tô màu theo loài hoa.
        Có thấy 3 nhóm tách rõ không?

        ### Bài 2
        Tạo dữ liệu 50 chiều với chỉ 3 feature thực sự (còn lại là nhiễu).
        Xem PCA có phát hiện được không thông qua explained variance.
        Gợi ý: `make_classification(n_features=50, n_informative=3, ...)`.

        ### Bài 3
        Trên dataset `fetch_olivetti_faces` (ảnh khuôn mặt 64×64 = 4096 chiều),
        áp dụng PCA giữ 50 PCs. Hiển thị 10 "eigenfaces" — hình ảnh hoá các PC.

        ### Bài 4 (so sánh)
        Trên digits, vẽ kết quả 2D của PCA, KernelPCA(rbf), và t-SNE. So sánh chất lượng tách cụm.
        """
    )
    return


@app.cell
def __(PCA, StandardScaler, plt, sns):
    # ========== BÀI 1 ==========
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    sc_b1 = StandardScaler().fit(iris.data)
    Z_iris = PCA(n_components=2).fit_transform(sc_b1.transform(iris.data))

    fig_b1, ax_b1 = plt.subplots(figsize=(7, 5))
    palette = sns.color_palette("Set1", 3)
    for i, name in enumerate(iris.target_names):
        mask = iris.target == i
        ax_b1.scatter(Z_iris[mask, 0], Z_iris[mask, 1],
                      label=name, color=palette[i], alpha=0.7)
    ax_b1.set_xlabel("PC1")
    ax_b1.set_ylabel("PC2")
    ax_b1.set_title("Iris — 4D → 2D")
    ax_b1.legend()
    fig_b1
    return Z_iris, ax_b1, fig_b1, i, iris, load_iris, mask, name, palette, sc_b1


@app.cell
def __(PCA, StandardScaler, np, plt):
    # ========== BÀI 2 ==========
    from sklearn.datasets import make_classification
    Xb2, yb2 = make_classification(
        n_samples=500, n_features=50, n_informative=3,
        n_redundant=0, n_repeated=0, random_state=0,
    )
    sc_b2 = StandardScaler().fit(Xb2)
    pca_b2 = PCA().fit(sc_b2.transform(Xb2))

    fig_b2, ax_b2 = plt.subplots(figsize=(7, 3.5))
    ax_b2.bar(np.arange(1, 11),
              pca_b2.explained_variance_ratio_[:10] * 100)
    ax_b2.set_xlabel("PC")
    ax_b2.set_ylabel("% variance")
    ax_b2.set_title("Top 10 PC giữ phần lớn variance — phát hiện 3 informative")
    fig_b2
    return Xb2, ax_b2, fig_b2, make_classification, pca_b2, sc_b2, yb2


@app.cell
def __(PCA, plt):
    # ========== BÀI 3 ==========
    from sklearn.datasets import fetch_olivetti_faces
    try:
        faces = fetch_olivetti_faces()
        Xf = faces.data
        face_loaded = True
    except Exception as e:
        print("Không tải được Olivetti faces:", e)
        face_loaded = False

    if face_loaded:
        pca_f = PCA(n_components=50).fit(Xf)
        fig_b3, axs_b3 = plt.subplots(2, 5, figsize=(11, 5))
        for i, ax in enumerate(axs_b3.flat):
            ax.imshow(pca_f.components_[i].reshape(64, 64), cmap="gray")
            ax.axis("off")
            ax.set_title(f"Eigenface {i+1}")
        fig_b3.tight_layout()
        fig_b3
    return Xf, ax, axs_b3, face_loaded, faces, fetch_olivetti_faces, fig_b3, i, pca_f


@app.cell
def __(StandardScaler, X_d, plt, y_d):
    # ========== BÀI 4 ==========
    from sklearn.decomposition import PCA, KernelPCA
    from sklearn.manifold import TSNE

    sc_b4 = StandardScaler().fit(X_d)
    Xs = sc_b4.transform(X_d)

    Z_pca   = PCA(n_components=2).fit_transform(Xs)
    Z_kpca  = KernelPCA(n_components=2, kernel="rbf",
                        gamma=0.001).fit_transform(Xs)
    Z_tsne  = TSNE(n_components=2, perplexity=30,
                   random_state=42, init="pca").fit_transform(Xs)

    fig_b4, axs_b4 = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, Z, title in zip(axs_b4,
                            [Z_pca, Z_kpca, Z_tsne],
                            ["PCA", "KernelPCA (rbf)", "t-SNE"]):
        ax.scatter(Z[:, 0], Z[:, 1], c=y_d, cmap="tab10", s=10, alpha=0.7)
        ax.set_title(title)
    fig_b4.tight_layout()
    fig_b4
    return (
        KernelPCA,
        PCA,
        TSNE,
        Xs,
        Z,
        Z_kpca,
        Z_pca,
        Z_tsne,
        ax,
        axs_b4,
        fig_b4,
        sc_b4,
        title,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        Quan sát: t-SNE thường tách cụm rõ nhất nhưng chỉ dùng để **trực quan hoá**
        (không nhúng được điểm mới). PCA nhanh và có thể inverse_transform.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - PCA = phép quay theo hướng variance lớn nhất, giữ k chiều đầu.
        - **Luôn StandardScaler trước**.
        - 90–95% variance là ngưỡng giữ chiều phổ biến.
        - Dùng PCA cho EDA, tăng tốc, khử nhiễu — không dùng khi cần giải thích từng feature.
        - Bước tiếp theo: **Cross-Validation & Model Evaluation** — đánh giá chuẩn mực.
        """
    )
    return


if __name__ == "__main__":
    app.run()
