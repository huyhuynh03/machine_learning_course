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
        # 📙 Bài 3.1 — K-Means Clustering

        ## 🎯 Mục tiêu
        - Hiểu thuật toán K-Means: gán cụm → cập nhật tâm.
        - Biết cách **chọn K** bằng Elbow method và Silhouette score.
        - Nhận diện **hạn chế** của K-Means: nhạy với khởi tạo, giả định cụm cầu.
        - Phân biệt với các thuật toán clustering khác: DBSCAN, Hierarchical.

        ## 📐 Khi nào dùng?
        - **Phân khúc khách hàng** (customer segmentation).
        - **Nén ảnh** (color quantization).
        - **Khám phá dữ liệu**: tìm nhóm tự nhiên trong dữ liệu chưa có nhãn.
        - Khởi tạo cho các thuật toán khác (vd: GMM).
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Thuật toán K-Means

        Cho `K` là số cụm cần tìm:

        1. **Khởi tạo**: chọn K điểm tâm ngẫu nhiên (centroids).
        2. **Lặp**:
           - **Gán**: mỗi điểm thuộc cụm có centroid gần nhất.
           - **Cập nhật**: centroid mới = trung bình của các điểm trong cụm.
        3. **Dừng** khi centroid không đổi nữa (hoặc đạt số iter max).

        ### Hàm mục tiêu (inertia / WCSS — Within-Cluster Sum of Squares):
        $$ J = \sum_{k=1}^{K} \sum_{x \in C_k} \|x - \mu_k\|^2 $$

        K-Means cố gắng **giảm** giá trị này. Nó hội tụ về cực tiểu cục bộ
        (không nhất thiết toàn cục → cần chạy nhiều lần khởi tạo).
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 2️⃣ Tự cài K-Means bằng NumPy")
    return


@app.cell
def __(np):
    def kmeans_scratch(X, k, n_iter=100, seed=0):
        rng = np.random.default_rng(seed)
        n = len(X)
        # Khởi tạo: chọn k điểm ngẫu nhiên làm centroids
        idx = rng.choice(n, k, replace=False)
        centroids = X[idx].copy()
        history = [centroids.copy()]
        labels = np.zeros(n, dtype=int)

        for _ in range(n_iter):
            # 1) Gán: mỗi điểm vào cụm có centroid gần nhất
            dists = np.linalg.norm(
                X[:, None, :] - centroids[None, :, :], axis=2
            )  # shape (n, k)
            new_labels = dists.argmin(axis=1)

            # 2) Cập nhật centroid
            new_centroids = np.array([
                X[new_labels == j].mean(axis=0) if (new_labels == j).any()
                else centroids[j]
                for j in range(k)
            ])

            # Hội tụ?
            if np.allclose(new_centroids, centroids):
                centroids = new_centroids
                labels = new_labels
                break
            centroids = new_centroids
            labels = new_labels
            history.append(centroids.copy())

        inertia = sum(
            np.linalg.norm(X[labels == j] - centroids[j], axis=1).sum() ** 2
            for j in range(k)
        )
        return labels, centroids, history, inertia
    return (kmeans_scratch,)


@app.cell
def __(kmeans_scratch, np, plt):
    # Sinh 3 cụm Gaussian
    rng = np.random.default_rng(0)
    Xa = rng.normal([-3, 0], 0.7, (100, 2))
    Xb = rng.normal([0, 3], 0.7, (100, 2))
    Xc = rng.normal([3, 0], 0.7, (100, 2))
    X_demo = np.vstack([Xa, Xb, Xc])

    labels, centroids, history, inertia = kmeans_scratch(X_demo, k=3, seed=42)

    fig_d, axs_d = plt.subplots(1, 2, figsize=(12, 5))
    axs_d[0].scatter(X_demo[:, 0], X_demo[:, 1], c="gray", alpha=0.5)
    axs_d[0].set_title("Trước khi clustering")

    axs_d[1].scatter(X_demo[:, 0], X_demo[:, 1], c=labels, cmap="viridis", alpha=0.7)
    axs_d[1].scatter(centroids[:, 0], centroids[:, 1],
                     c="red", marker="X", s=200, edgecolors="black",
                     label="centroids")
    axs_d[1].set_title(f"Sau {len(history)} iter (inertia={inertia:.1f})")
    axs_d[1].legend()
    fig_d
    return X_demo, Xa, Xb, Xc, axs_d, centroids, fig_d, history, inertia, labels, rng


@app.cell
def __(history, plt):
    # Quan sát centroid di chuyển qua các iteration
    fig_h, ax_h = plt.subplots(figsize=(7, 5))
    arr = __import__("numpy").array(history)
    for k in range(arr.shape[1]):
        ax_h.plot(arr[:, k, 0], arr[:, k, 1], "o-", label=f"centroid {k}")
    ax_h.set_title("Quỹ đạo centroid qua các iteration")
    ax_h.legend()
    fig_h
    return arr, ax_h, fig_h, k


@app.cell
def __(mo):
    mo.md("## 3️⃣ K-Means với scikit-learn")
    return


@app.cell
def __(X_demo):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X_demo)
    print("Inertia    :", round(km.inertia_, 2))
    print("Centroids  :")
    print(km.cluster_centers_.round(2))
    print("Labels[:10]:", km.labels_[:10])
    return KMeans, km


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Chọn K — Elbow Method

        Vẽ inertia theo K. Inertia luôn giảm khi K tăng (K=N → inertia=0). Tìm "khuỷu tay"
        — điểm mà tăng K thêm không giảm inertia bao nhiêu nữa.
        """
    )
    return


@app.cell
def __(KMeans, X_demo, plt):
    inertias = []
    Ks = list(range(1, 10))
    for k_val in Ks:
        km_ = KMeans(n_clusters=k_val, n_init=10, random_state=42).fit(X_demo)
        inertias.append(km_.inertia_)

    fig_e, ax_e = plt.subplots(figsize=(7, 4))
    ax_e.plot(Ks, inertias, "o-")
    ax_e.axvline(3, color="red", linestyle="--", alpha=0.5, label="elbow")
    ax_e.set_xlabel("K")
    ax_e.set_ylabel("Inertia")
    ax_e.set_title("Elbow Method")
    ax_e.legend()
    fig_e
    return Ks, ax_e, fig_e, inertias, k_val, km_


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Silhouette Score — đánh giá định lượng

        Đo độ "phù hợp" của mỗi điểm với cụm của nó so với cụm khác:
        $$ s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} $$

        - `a(i)`: khoảng cách trung bình tới các điểm cùng cụm.
        - `b(i)`: khoảng cách trung bình tới cụm gần nhất khác.
        - `s(i) ∈ [-1, 1]`: gần 1 → cụm tốt, ≤ 0 → cụm sai.
        """
    )
    return


@app.cell
def __(KMeans, X_demo, plt):
    from sklearn.metrics import silhouette_score

    sils = []
    Ks_ = list(range(2, 9))
    for k_val in Ks_:
        labels_ = KMeans(n_clusters=k_val, n_init=10,
                         random_state=42).fit_predict(X_demo)
        sils.append(silhouette_score(X_demo, labels_))

    fig_s, ax_s = plt.subplots(figsize=(7, 3.5))
    ax_s.plot(Ks_, sils, "o-")
    ax_s.set_xlabel("K")
    ax_s.set_ylabel("Silhouette score")
    ax_s.set_title("Silhouette theo K (cao hơn = tốt hơn)")
    fig_s
    return Ks_, ax_s, fig_s, k_val, labels_, silhouette_score, sils


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Bẫy của K-Means

        ### 6.1 Nhạy với khởi tạo
        Khởi tạo random tệ → kết quả tệ. Giải pháp: **K-Means++** (mặc định trong sklearn)
        chọn centroids ban đầu cách xa nhau, tốt hơn nhiều random thuần.

        ### 6.2 Phải chỉ định K
        Bạn không biết K → phải thử qua Elbow / Silhouette.

        ### 6.3 Giả định cụm hình cầu, kích thước tương đương
        Với cụm hình thon dài, có lồng nhau → K-Means thất bại.
        """
    )
    return


@app.cell
def __(KMeans, np, plt):
    from sklearn.datasets import make_moons
    Xm, ym = make_moons(n_samples=300, noise=0.07, random_state=0)
    km_m = KMeans(n_clusters=2, n_init=10, random_state=42).fit(Xm)

    fig_b, axs_b = plt.subplots(1, 2, figsize=(11, 4))
    axs_b[0].scatter(Xm[:, 0], Xm[:, 1], c=ym, cmap="coolwarm", s=15)
    axs_b[0].set_title("Nhãn thật (moons)")

    axs_b[1].scatter(Xm[:, 0], Xm[:, 1], c=km_m.labels_, cmap="coolwarm", s=15)
    axs_b[1].scatter(*km_m.cluster_centers_.T, c="green", marker="X", s=200)
    axs_b[1].set_title("K-Means: thất bại! (chỉ chia tuyến tính)")
    fig_b
    return Xm, axs_b, fig_b, km_m, make_moons, ym


@app.cell
def __(mo):
    mo.md(
        r"""
        Khi cụm phi tuyến → dùng:
        - **DBSCAN** (Density-Based): tự tìm số cụm dựa trên mật độ.
        - **Spectral Clustering**: chiếu sang không gian khác trước khi cluster.
        - **Hierarchical Clustering**: xây cây cụm.
        """
    )
    return


@app.cell
def __(plt):
    from sklearn.cluster import DBSCAN
    from sklearn.datasets import make_moons as mm
    Xm2, _ = mm(n_samples=300, noise=0.07, random_state=0)
    db = DBSCAN(eps=0.2, min_samples=5).fit(Xm2)
    fig_db, ax_db = plt.subplots(figsize=(6, 4))
    ax_db.scatter(Xm2[:, 0], Xm2[:, 1], c=db.labels_, cmap="coolwarm", s=15)
    ax_db.set_title(f"DBSCAN (tìm được {len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)} cụm)")
    fig_db
    return DBSCAN, Xm2, ax_db, db, fig_db, mm


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Ứng dụng — Phân khúc khách hàng

        Giả sử có dữ liệu thẻ tín dụng: thu nhập, chi tiêu, lãi suất, mức sử dụng...
        K-Means giúp xác định **phân khúc khách hàng** để marketing.
        """
    )
    return


@app.cell
def __(KMeans, np, pd):
    from sklearn.preprocessing import StandardScaler

    # Sinh dữ liệu khách hàng giả lập (3 phân khúc rõ rệt)
    rng_c = np.random.default_rng(42)
    n_each = 80

    # Phân khúc 1: Trẻ — thu nhập thấp, chi tiêu cao
    seg1 = rng_c.normal([25, 30, 80], [3, 5, 10], (n_each, 3))
    # Phân khúc 2: Trung niên — thu nhập cao, chi tiêu vừa
    seg2 = rng_c.normal([45, 100, 50], [5, 15, 10], (n_each, 3))
    # Phân khúc 3: Cao niên — thu nhập trung bình, chi tiêu thấp
    seg3 = rng_c.normal([60, 60, 30], [5, 10, 8], (n_each, 3))

    df_cust = pd.DataFrame(
        np.vstack([seg1, seg2, seg3]),
        columns=["Age", "Income", "SpendingScore"]
    )

    sc = StandardScaler().fit(df_cust)
    X_sc = sc.transform(df_cust)

    km_c = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X_sc)
    df_cust["Cluster"] = km_c.labels_
    df_cust.groupby("Cluster").mean().round(1)
    return (
        StandardScaler,
        X_sc,
        df_cust,
        km_c,
        n_each,
        rng_c,
        sc,
        seg1,
        seg2,
        seg3,
    )


@app.cell
def __(df_cust, plt, sns):
    fig_c, ax_c = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df_cust, x="Income", y="SpendingScore",
                    hue="Cluster", palette="Set1", s=50, ax=ax_c)
    ax_c.set_title("Customer segmentation — Income vs SpendingScore")
    fig_c
    return ax_c, fig_c


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 8️⃣ K-Means cho nén ảnh (Color Quantization)

        Mỗi pixel là một điểm trong không gian RGB (3D). K-Means tìm `K` màu đại diện
        và thay mỗi pixel bằng centroid gần nhất → giảm số màu xuống còn K.
        """
    )
    return


@app.cell
def __(KMeans, np, plt):
    # Tạo ảnh giả lập 100x100x3
    rng_i = np.random.default_rng(0)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:50, :50] = [200, 50, 50]   # đỏ
    img[:50, 50:] = [50, 200, 50]   # xanh lá
    img[50:, :50] = [50, 50, 200]   # xanh dương
    img[50:, 50:] = [200, 200, 50]  # vàng
    img = img + rng_i.integers(-30, 30, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    pixels = img.reshape(-1, 3)

    fig_q, axs_q = plt.subplots(1, 4, figsize=(15, 4))
    axs_q[0].imshow(img)
    axs_q[0].set_title(f"Gốc ({len(np.unique(pixels.view(np.dtype((np.void, 3))))):,} màu)")
    axs_q[0].axis("off")

    for ax, K in zip(axs_q[1:], [2, 4, 8]):
        km_i = KMeans(n_clusters=K, n_init=5, random_state=42).fit(pixels)
        new_pixels = km_i.cluster_centers_[km_i.labels_].astype(np.uint8)
        ax.imshow(new_pixels.reshape(img.shape))
        ax.set_title(f"K = {K} màu")
        ax.axis("off")
    fig_q
    return K, ax, axs_q, fig_q, img, km_i, new_pixels, pixels, rng_i


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        ### Bài 1
        Sinh dữ liệu bằng `make_blobs(n_samples=500, centers=4, cluster_std=1.0)`.
        - Dùng Elbow + Silhouette để xác định K.
        - Vẽ kết quả clustering.

        ### Bài 2
        Trên iris (bỏ nhãn), chạy KMeans với K=3. Compare với nhãn thật bằng
        `sklearn.metrics.adjusted_rand_score`. Mô hình tìm đúng cấu trúc không?

        ### Bài 3
        Khởi tạo K-Means với `init='random'` thay vì `'k-means++'`. Chạy 10 lần với seed khác nhau,
        in inertia. Bạn thấy gì? Vì sao K-Means++ tốt hơn?

        ### Bài 4 (so sánh)
        Trên `make_moons`, áp dụng KMeans, DBSCAN, AgglomerativeClustering. Vẽ kết quả 3 thuật toán.
        Cái nào tách đúng?
        """
    )
    return


@app.cell
def __(KMeans, plt, silhouette_score):
    # ========== BÀI 1 ==========
    from sklearn.datasets import make_blobs
    Xb1, yb1 = make_blobs(n_samples=500, centers=4,
                          cluster_std=1.0, random_state=0)
    Ks_b1 = list(range(2, 9))
    inert, sil = [], []
    for k_ in Ks_b1:
        km_ = KMeans(n_clusters=k_, n_init=10, random_state=42).fit(Xb1)
        inert.append(km_.inertia_)
        sil.append(silhouette_score(Xb1, km_.labels_))

    fig_b1, axs_b1 = plt.subplots(1, 3, figsize=(15, 4))
    axs_b1[0].plot(Ks_b1, inert, "o-")
    axs_b1[0].set_title("Elbow")
    axs_b1[1].plot(Ks_b1, sil, "o-")
    axs_b1[1].set_title("Silhouette")

    km_best = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Xb1)
    axs_b1[2].scatter(Xb1[:, 0], Xb1[:, 1], c=km_best.labels_, cmap="tab10", s=10)
    axs_b1[2].scatter(*km_best.cluster_centers_.T, c="red", marker="X", s=200)
    axs_b1[2].set_title("K = 4")
    fig_b1.tight_layout()
    fig_b1
    return Ks_b1, Xb1, axs_b1, fig_b1, inert, k_, km_, km_best, make_blobs, sil, yb1


@app.cell
def __(KMeans):
    # ========== BÀI 2 ==========
    from sklearn.datasets import load_iris
    from sklearn.metrics import adjusted_rand_score
    iris = load_iris()
    km_ir = KMeans(n_clusters=3, n_init=10, random_state=42).fit(iris.data)
    print(f"Adjusted Rand Index: {adjusted_rand_score(iris.target, km_ir.labels_):.4f}")
    print("(1.0 = trùng khớp hoàn toàn, 0 = ngẫu nhiên)")
    return adjusted_rand_score, iris, km_ir, load_iris


@app.cell
def __(KMeans, X_demo):
    # ========== BÀI 3 ==========
    print("init='random' với 10 seed:")
    for seed in range(10):
        km_r = KMeans(n_clusters=3, init="random", n_init=1,
                      random_state=seed).fit(X_demo)
        print(f"  seed={seed}: inertia={km_r.inertia_:.2f}")

    print("\ninit='k-means++' với 10 seed:")
    for seed in range(10):
        km_p = KMeans(n_clusters=3, init="k-means++", n_init=1,
                      random_state=seed).fit(X_demo)
        print(f"  seed={seed}: inertia={km_p.inertia_:.2f}")
    return km_p, km_r, seed


@app.cell
def __(DBSCAN, KMeans, make_moons, plt):
    # ========== BÀI 4 ==========
    from sklearn.cluster import AgglomerativeClustering
    Xb4, _ = make_moons(n_samples=300, noise=0.07, random_state=0)

    km_b4 = KMeans(n_clusters=2, n_init=10, random_state=42).fit(Xb4)
    db_b4 = DBSCAN(eps=0.2, min_samples=5).fit(Xb4)
    ag_b4 = AgglomerativeClustering(n_clusters=2, linkage="single").fit(Xb4)

    fig_b4, axs_b4 = plt.subplots(1, 3, figsize=(15, 4))
    for ax_, m_, name in zip(axs_b4,
                             [km_b4, db_b4, ag_b4],
                             ["KMeans", "DBSCAN", "Agglomerative (single)"]):
        ax_.scatter(Xb4[:, 0], Xb4[:, 1], c=m_.labels_, cmap="coolwarm", s=15)
        ax_.set_title(name)
    fig_b4.tight_layout()
    fig_b4
    return AgglomerativeClustering, Xb4, ag_b4, ax_, axs_b4, db_b4, fig_b4, km_b4, m_, name


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - K-Means: gán → cập nhật → lặp. Đơn giản và phổ biến.
        - **Bắt buộc scale dữ liệu** trước khi clustering (khoảng cách Euclidean).
        - Chọn K bằng Elbow + Silhouette + kiến thức nghiệp vụ.
        - Khi cụm phi tuyến / khác mật độ → đổi sang DBSCAN, GMM hoặc Spectral.
        - Bước tiếp theo: **PCA** — giảm chiều dữ liệu.
        """
    )
    return


if __name__ == "__main__":
    app.run()
