import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def __():
    import marimo as mo
    import numpy as np
    return mo, np


@app.cell
def __(mo):
    mo.md(
        r"""
        # 📘 Bài 1 — NumPy: Nền tảng tính toán số học của Python

        ## 🎯 Mục tiêu
        - Hiểu vì sao NumPy là **bắt buộc** trước khi học ML.
        - Nắm vững `ndarray`, indexing, slicing, broadcasting.
        - Làm quen với các phép toán đại số tuyến tính cơ bản.

        ## 🤔 Vì sao phải học NumPy trước?
        Mọi thư viện ML (scikit-learn, TensorFlow, PyTorch...) đều **xây trên NumPy**:

        - Dữ liệu input cho mô hình là một **mảng 2D** `(n_samples, n_features)`.
        - Trọng số mô hình là **vector / ma trận**.
        - Phép `forward` của mạng neural = **nhân ma trận**.

        Nếu bạn không thoải mái với mảng NumPy, bạn sẽ rất khó debug code ML.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 1️⃣ Tạo mảng (ndarray)")
    return


@app.cell
def __(np):
    # Từ list Python
    a = np.array([1, 2, 3, 4, 5])
    print("a =", a)
    print("dtype:", a.dtype, "| shape:", a.shape, "| ndim:", a.ndim)
    return (a,)


@app.cell
def __(np):
    # Mảng 2D (ma trận)
    M = np.array([[1, 2, 3],
                  [4, 5, 6]])
    print("M =\n", M)
    print("shape:", M.shape)  # (2 hàng, 3 cột)
    return (M,)


@app.cell
def __(np):
    # Tạo nhanh các mảng đặc biệt
    print("zeros:\n", np.zeros((2, 3)))
    print("ones:\n", np.ones((2, 3)))
    print("eye (ma trận đơn vị):\n", np.eye(3))
    print("arange:", np.arange(0, 10, 2))     # [0,2,4,6,8]
    print("linspace:", np.linspace(0, 1, 5))   # 5 điểm từ 0..1
    return


@app.cell
def __(np):
    # Sinh số ngẫu nhiên — RẤT hay dùng trong ML
    rng = np.random.default_rng(seed=42)
    print("uniform [0,1):", rng.random(5))
    print("normal:", rng.normal(loc=0, scale=1, size=5))
    print("randint:", rng.integers(0, 10, size=5))
    return (rng,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Indexing & Slicing

        Cú pháp `arr[hàng, cột]`. Slice `start:stop:step` giống Python list nhưng mạnh hơn.
        """
    )
    return


@app.cell
def __(np):
    A = np.arange(1, 13).reshape(3, 4)
    print("A =\n", A)
    print("A[0, 1]   =", A[0, 1])         # phần tử
    print("A[:, 1]   =", A[:, 1])         # cả cột 1
    print("A[1, :]   =", A[1, :])         # cả hàng 1
    print("A[0:2,1:3]=\n", A[0:2, 1:3])   # sub-matrix
    return (A,)


@app.cell
def __(A):
    # Boolean indexing — siêu mạnh!
    mask = A > 6
    print("mask:\n", mask)
    print("A[A>6] =", A[mask])  # lấy các phần tử > 6
    return (mask,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 3️⃣ Broadcasting — phép màu của NumPy

        Cho phép thực hiện phép toán giữa hai mảng có **shape khác nhau** mà không cần loop.
        """
    )
    return


@app.cell
def __(np):
    x = np.array([1, 2, 3])
    print("x + 10  =", x + 10)         # scalar broadcast
    print("x * 2   =", x * 2)
    print("x ** 2  =", x ** 2)

    # Broadcasting với ma trận
    B = np.array([[1, 2, 3],
                  [4, 5, 6]])
    print("B + x =\n", B + x)  # x được "phát" lên từng hàng của B
    return B, x


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Đại số tuyến tính cơ bản

        - **Tích vô hướng**: `a @ b` hoặc `np.dot(a, b)`.
        - **Nhân ma trận**: `A @ B`.
        - **Chuyển vị**: `A.T`.
        - **Nghịch đảo**: `np.linalg.inv(A)`.
        """
    )
    return


@app.cell
def __(np):
    u = np.array([1, 2, 3])
    v = np.array([4, 5, 6])
    print("u . v   =", u @ v)            # = 32
    print("|u|     =", np.linalg.norm(u)) # độ dài vector

    P = np.array([[1, 2], [3, 4]])
    Q = np.array([[5, 6], [7, 8]])
    print("P @ Q =\n", P @ Q)
    print("P.T  =\n", P.T)
    print("inv(P) =\n", np.linalg.inv(P))
    return P, Q, u, v


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Hàm thống kê tổng hợp (rất hay gặp khi tiền xử lý ML)
        """
    )
    return


@app.cell
def __(np, rng):
    data = rng.normal(loc=50, scale=10, size=(4, 5))
    print("data =\n", data.round(2))
    print("mean toàn bộ      :", data.mean().round(3))
    print("mean theo cột     :", data.mean(axis=0).round(3))  # axis=0 -> theo CỘT
    print("mean theo hàng    :", data.mean(axis=1).round(3))  # axis=1 -> theo HÀNG
    print("std               :", data.std().round(3))
    print("min/max           :", data.min().round(3), "/", data.max().round(3))
    print("argmax (vị trí max):", np.argmax(data))
    return (data,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Reshape / Stack / Concat
        """
    )
    return


@app.cell
def __(np):
    arr = np.arange(12)
    print("reshape (3,4):\n", arr.reshape(3, 4))
    print("reshape (-1,2):\n", arr.reshape(-1, 2))   # -1 = NumPy tự suy ra

    a1 = np.array([1, 2, 3])
    a2 = np.array([4, 5, 6])
    print("vstack:\n", np.vstack([a1, a2]))   # ghép theo chiều dọc
    print("hstack:", np.hstack([a1, a2]))     # ghép theo chiều ngang
    print("concat axis=0 (2D):\n",
          np.concatenate([a1.reshape(1, 3), a2.reshape(1, 3)], axis=0))
    return a1, a2, arr


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        > **Yêu cầu**: Hoàn thành các bài tập bằng cách thay thế phần `# TODO` ở các cell dưới.

        ### Bài 1
        Tạo mảng các số chẵn từ 2 đến 20 bằng `np.arange`.

        ### Bài 2
        Cho `M` là ma trận 5×5 sinh ngẫu nhiên trong `[0, 100)`. Hãy:
          1. In ra giá trị trung bình của **mỗi cột**.
          2. Đếm số phần tử > 50.
          3. Thay tất cả các phần tử > 50 bằng `-1`.

        ### Bài 3
        Cho hai vector `u, v` 3 chiều. Tính **góc** giữa chúng (theo độ).
        Gợi ý: `cos(θ) = (u·v) / (|u||v|)`, dùng `np.arccos` rồi `np.degrees`.

        ### Bài 4 (chuẩn hoá dữ liệu — kỹ thuật ML)
        Cho mảng `X` shape `(100, 3)` ngẫu nhiên. Hãy chuẩn hoá theo z-score:
        $$ X_{\text{scaled}} = \frac{X - \mu}{\sigma} $$
        sao cho mỗi cột có mean ≈ 0 và std ≈ 1. Kiểm tra lại bằng `.mean(axis=0)`.
        """
    )
    return


@app.cell
def __(np):
    # ========== BÀI 1 ==========
    bai1 = np.arange(2, 21, 2)  # TODO: thay bằng giải pháp của bạn
    print("Bài 1:", bai1)
    return (bai1,)


@app.cell
def __(np):
    # ========== BÀI 2 ==========
    rng2 = np.random.default_rng(0)
    M2 = rng2.integers(0, 100, size=(5, 5))
    print("M2 =\n", M2)
    print("Mean theo cột:", M2.mean(axis=0))
    print("Số phần tử > 50:", (M2 > 50).sum())
    M2_replaced = np.where(M2 > 50, -1, M2)
    print("Sau khi thay:\n", M2_replaced)
    return M2, M2_replaced, rng2


@app.cell
def __(np):
    # ========== BÀI 3 ==========
    u3 = np.array([1.0, 0.0, 0.0])
    v3 = np.array([1.0, 1.0, 0.0])
    cos_theta = (u3 @ v3) / (np.linalg.norm(u3) * np.linalg.norm(v3))
    theta_deg = np.degrees(np.arccos(cos_theta))
    print(f"Góc giữa u và v ≈ {theta_deg:.2f}°")  # mong đợi 45°
    return cos_theta, theta_deg, u3, v3


@app.cell
def __(np):
    # ========== BÀI 4 ==========
    rng4 = np.random.default_rng(1)
    X = rng4.normal(loc=10, scale=5, size=(100, 3))
    X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)
    print("Mean sau scale:", X_scaled.mean(axis=0).round(6))
    print("Std  sau scale:", X_scaled.std(axis=0).round(6))
    return X, X_scaled, rng4


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - Mảng NumPy nhanh hơn list Python ~50–100 lần do được viết bằng C.
        - Biết **shape**, **axis**, **broadcasting** → debug ML dễ gấp đôi.
        - Bước tiếp theo: học **Pandas** để xử lý dữ liệu dạng bảng.
        """
    )
    return


if __name__ == "__main__":
    app.run()
