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
        # 📗 Bài 2.1 — Linear Regression (Hồi quy tuyến tính)

        ## 🎯 Mục tiêu
        - Hiểu trực giác hình học và công thức toán của hồi quy tuyến tính.
        - Nắm 2 cách giải: **Normal Equation** và **Gradient Descent**.
        - Đánh giá bằng MSE, RMSE, MAE, R².
        - Mở rộng: Ridge / Lasso (regularization).

        ## 📐 Khi nào dùng?
        - Bài toán **regression** (target liên tục): giá nhà, doanh thu, nhiệt độ...
        - Là **mô hình baseline** đầu tiên cần thử trước khi đến mô hình phức tạp.
        - Khi bạn cần một mô hình **dễ giải thích** (mỗi feature có 1 hệ số).
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Lý thuyết

        ### 1.1 Mô hình
        Với 1 feature:
        $$ \hat{y} = w_0 + w_1 x $$

        Với nhiều feature (vectorized):
        $$ \hat{y} = \mathbf{w}^\top \mathbf{x} + b $$

        Hoặc viết gọn (thêm cột bias):
        $$ \hat{\mathbf{y}} = \mathbf{X} \mathbf{w} $$

        ### 1.2 Hàm mất mát — Mean Squared Error (MSE)
        $$ J(\mathbf{w}) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2 $$

        Mục tiêu: tìm `w` để **J nhỏ nhất**.

        ### 1.3 Hai cách giải
        - **Normal Equation** (giải tích, đóng kín):
          $$ \mathbf{w}^* = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y} $$
          - Ưu: 1 dòng code, không cần learning rate.
          - Nhược: chậm khi nhiều feature (>10 000), cần ma trận khả nghịch.

        - **Gradient Descent** (lặp):
          $$ \mathbf{w} \leftarrow \mathbf{w} - \alpha \nabla J(\mathbf{w}) $$
          - Ưu: scale tốt với big data, dùng được cho mọi mô hình khác.
          - Nhược: phải chọn `α`, phải scale dữ liệu.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 2️⃣ Tự cài Linear Regression bằng NumPy")
    return


@app.cell
def __(np):
    # Tạo dữ liệu giả lập: y = 4 + 3x + noise
    rng = np.random.default_rng(42)
    m = 100
    X_raw = 2 * rng.random((m, 1))
    y = 4 + 3 * X_raw[:, 0] + rng.normal(0, 1, m)
    print("X_raw shape:", X_raw.shape, "| y shape:", y.shape)
    return X_raw, m, rng, y


@app.cell
def __(np):
    def add_bias(X):
        """Thêm cột 1 cho intercept."""
        return np.c_[np.ones((len(X), 1)), X]
    return (add_bias,)


@app.cell
def __(X_raw, add_bias, np, y):
    # ---- Cách 1: Normal Equation ----
    Xb = add_bias(X_raw)
    w_neq = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y
    print("Normal Equation w =", w_neq.round(3))  # mong đợi ≈ [4, 3]
    return Xb, w_neq


@app.cell
def __(Xb, np, y):
    # ---- Cách 2: Gradient Descent ----
    def gradient_descent(X, y, lr=0.05, n_iter=1000):
        m_, n = X.shape
        w = np.zeros(n)
        history = []
        for _ in range(n_iter):
            y_hat = X @ w
            err = y_hat - y
            grad = (1 / m_) * (X.T @ err)
            w = w - lr * grad
            history.append((err ** 2).mean())
        return w, history

    w_gd, loss_hist = gradient_descent(Xb, y)
    print("Gradient Descent w =", w_gd.round(3))
    return gradient_descent, loss_hist, w_gd


@app.cell
def __(loss_hist, plt):
    fig_loss, ax_loss = plt.subplots(figsize=(7, 3))
    ax_loss.plot(loss_hist)
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel("MSE")
    ax_loss.set_title("Đường cong hội tụ của Gradient Descent")
    fig_loss
    return ax_loss, fig_loss


@app.cell
def __(X_raw, np, plt, w_neq, y):
    # Vẽ đường hồi quy
    fig_fit, ax_fit = plt.subplots(figsize=(7, 4))
    ax_fit.scatter(X_raw, y, alpha=0.6, label="Data")
    x_line = np.linspace(0, 2, 100).reshape(-1, 1)
    y_line = w_neq[0] + w_neq[1] * x_line.ravel()
    ax_fit.plot(x_line, y_line, color="red", linewidth=2, label="Fit")
    ax_fit.set_xlabel("x")
    ax_fit.set_ylabel("y")
    ax_fit.set_title("Linear fit (Normal Equation)")
    ax_fit.legend()
    fig_fit
    return ax_fit, fig_fit, x_line, y_line


@app.cell
def __(mo):
    mo.md("## 3️⃣ Dùng scikit-learn (cách thực tế)")
    return


@app.cell
def __():
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler
    return (
        Lasso,
        LinearRegression,
        Ridge,
        StandardScaler,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
        train_test_split,
    )


@app.cell
def __(LinearRegression, X_raw, y):
    lr = LinearRegression().fit(X_raw, y)
    print(f"intercept = {lr.intercept_:.3f}")
    print(f"coef      = {lr.coef_.round(3)}")
    return (lr,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Bài toán thực tế — Dự đoán giá nhà California
        """
    )
    return


@app.cell
def __():
    from sklearn.datasets import fetch_california_housing
    cali = fetch_california_housing(as_frame=True)
    X_cal = cali.data
    y_cal = cali.target  # giá nhà (đơn vị: 100k USD)
    print("Shape:", X_cal.shape)
    print("Features:", list(X_cal.columns))
    X_cal.head()
    return X_cal, cali, fetch_california_housing, y_cal


@app.cell
def __(
    LinearRegression,
    StandardScaler,
    X_cal,
    mean_absolute_error,
    mean_squared_error,
    np,
    r2_score,
    train_test_split,
    y_cal,
):
    Xtr, Xte, ytr, yte = train_test_split(
        X_cal, y_cal, test_size=0.2, random_state=42
    )

    # Tuyến tính nhạy cảm với scale → nên StandardScaler
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    model = LinearRegression().fit(Xtr_s, ytr)
    y_pred = model.predict(Xte_s)

    mse = mean_squared_error(yte, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(yte, y_pred)
    r2 = r2_score(yte, y_pred)

    print(f"MSE  = {mse:.4f}")
    print(f"RMSE = {rmse:.4f}  (sai số trung bình ~ ${rmse*100_000:,.0f})")
    print(f"MAE  = {mae:.4f}")
    print(f"R²   = {r2:.4f}  (giải thích {r2*100:.1f}% phương sai)")
    return (
        Xte,
        Xte_s,
        Xtr,
        Xtr_s,
        mae,
        model,
        mse,
        r2,
        rmse,
        scaler,
        y_pred,
        yte,
        ytr,
    )


@app.cell
def __(X_cal, model, pd):
    # Đặc trưng nào quan trọng nhất?
    coef_df = pd.DataFrame({
        "feature": X_cal.columns,
        "coef": model.coef_,
    }).sort_values("coef", key=abs, ascending=False)
    coef_df
    return (coef_df,)


@app.cell
def __(plt, y_pred, yte):
    fig_p, ax_p = plt.subplots(figsize=(6, 5))
    ax_p.scatter(yte, y_pred, alpha=0.3, s=10)
    lim = (yte.min(), yte.max())
    ax_p.plot(lim, lim, "r--", label="y = ŷ")
    ax_p.set_xlabel("Giá trị thực")
    ax_p.set_ylabel("Giá trị dự đoán")
    ax_p.set_title("Predicted vs Actual")
    ax_p.legend()
    fig_p
    return ax_p, fig_p, lim


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Đánh giá metric — chọn cái nào?

        | Metric | Công thức | Khi nào dùng |
        |---|---|---|
        | **MSE** | $\frac{1}{n}\sum (y-\hat y)^2$ | Tối ưu (smooth, đạo hàm dễ) |
        | **RMSE** | $\sqrt{\text{MSE}}$ | Cùng đơn vị với y → dễ hiểu |
        | **MAE** | $\frac{1}{n}\sum \lvert y-\hat y\rvert$ | Robust với outlier |
        | **R²** | $1 - \frac{\text{SSres}}{\text{SStot}}$ | Đo % phương sai được giải thích, không phụ thuộc đơn vị |

        ⚠️ **R² âm** không phải lỗi — nghĩa là mô hình tệ hơn cả việc chỉ đoán bằng giá trị trung bình.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Regularization — chống overfit

        Khi feature nhiều / có collinearity, hệ số `w` có thể "nổ" khiến mô hình không ổn định.
        Ta thêm hình phạt vào loss:

        - **Ridge (L2)**: $J + \lambda \sum w_i^2$ — co hệ số về 0 nhưng không bằng 0.
        - **Lasso (L1)**: $J + \lambda \sum |w_i|$ — đẩy hệ số yếu về **đúng 0** → chọn feature tự động.
        - **ElasticNet**: kết hợp cả hai.

        Quy tắc tay:
        - Nhiều feature, không biết bỏ cái nào → **Lasso**.
        - Tất cả feature đều có ý nghĩa → **Ridge**.
        - Khi không chắc → **ElasticNet**.
        """
    )
    return


@app.cell
def __(
    Lasso,
    LinearRegression,
    Ridge,
    Xte_s,
    Xtr_s,
    np,
    r2_score,
    yte,
    ytr,
):
    print("Mô hình         | R² test | #non-zero coefs")
    for name, m in [
        ("LinearRegression", LinearRegression()),
        ("Ridge α=1.0     ", Ridge(alpha=1.0)),
        ("Lasso α=0.1     ", Lasso(alpha=0.1)),
        ("Lasso α=1.0     ", Lasso(alpha=1.0)),
    ]:
        m.fit(Xtr_s, ytr)
        r2_ = r2_score(yte, m.predict(Xte_s))
        n_nonzero = int((np.abs(m.coef_) > 1e-6).sum())
        print(f"{name} | {r2_:.4f} | {n_nonzero}")
    return m, n_nonzero, name, r2_


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        ### Bài 1
        Dùng `make_regression` của sklearn tạo dữ liệu, áp dụng `LinearRegression` rồi so sánh
        `coef_` với hệ số thật mà sklearn trả về.

        ### Bài 2
        Trên tập California Housing:
          - Đổi `Ridge(alpha=...)` lần lượt với `0.01, 0.1, 1, 10, 100`.
          - Vẽ R² theo alpha (trục x dạng log).
          - α tốt nhất là bao nhiêu?

        ### Bài 3 (feature engineering thủ công)
        Thêm feature `RoomsPerHousehold = AveRooms / AveOccup`. R² có cải thiện không?

        ### Bài 4 (hồi quy đa thức)
        Fit `y = 0.5*x² + x + 2 + noise` bằng **LinearRegression** với feature `[x, x²]`.
        So với chỉ `[x]` thuần.
        """
    )
    return


@app.cell
def __(LinearRegression, np):
    # ========== BÀI 1 ==========
    from sklearn.datasets import make_regression
    Xr, yr, true_coef = make_regression(
        n_samples=200, n_features=5, noise=10,
        coef=True, random_state=0,
    )
    lr_b1 = LinearRegression().fit(Xr, yr)
    print("Coef thật :", np.round(true_coef, 2))
    print("Coef học  :", np.round(lr_b1.coef_, 2))
    return Xr, lr_b1, make_regression, true_coef, yr


@app.cell
def __(Ridge, Xte_s, Xtr_s, plt, r2_score, yte, ytr):
    # ========== BÀI 2 ==========
    alphas = [0.01, 0.1, 1, 10, 100]
    r2s = []
    for a in alphas:
        rid = Ridge(alpha=a).fit(Xtr_s, ytr)
        r2s.append(r2_score(yte, rid.predict(Xte_s)))

    fig_b2, ax_b2 = plt.subplots(figsize=(6, 3.5))
    ax_b2.plot(alphas, r2s, "o-")
    ax_b2.set_xscale("log")
    ax_b2.set_xlabel("alpha (log scale)")
    ax_b2.set_ylabel("R² test")
    ax_b2.set_title("Ridge — R² theo alpha")
    fig_b2
    return a, alphas, ax_b2, fig_b2, r2s, rid


@app.cell
def __(
    LinearRegression,
    StandardScaler,
    X_cal,
    mean_squared_error,
    np,
    r2_score,
    train_test_split,
    y_cal,
):
    # ========== BÀI 3 ==========
    X_fe = X_cal.copy()
    X_fe["RoomsPerHousehold"] = X_fe["AveRooms"] / X_fe["AveOccup"]

    Xtr_fe, Xte_fe, ytr_fe, yte_fe = train_test_split(
        X_fe, y_cal, test_size=0.2, random_state=42
    )
    sc_fe = StandardScaler().fit(Xtr_fe)
    lr_fe = LinearRegression().fit(sc_fe.transform(Xtr_fe), ytr_fe)
    pred_fe = lr_fe.predict(sc_fe.transform(Xte_fe))
    print(f"R² với feature mới: {r2_score(yte_fe, pred_fe):.4f}")
    print(f"RMSE với feature mới: {np.sqrt(mean_squared_error(yte_fe, pred_fe)):.4f}")
    return X_fe, Xte_fe, Xtr_fe, lr_fe, pred_fe, sc_fe, yte_fe, ytr_fe


@app.cell
def __(LinearRegression, np, plt, r2_score):
    # ========== BÀI 4 ==========
    rng4 = np.random.default_rng(7)
    x4 = np.linspace(-3, 3, 200).reshape(-1, 1)
    y4 = 0.5 * x4.ravel() ** 2 + x4.ravel() + 2 + rng4.normal(0, 1, 200)

    # Mô hình bậc 1
    m1 = LinearRegression().fit(x4, y4)
    # Mô hình bậc 2
    X2 = np.c_[x4, x4 ** 2]
    m2 = LinearRegression().fit(X2, y4)

    print(f"R² bậc 1: {r2_score(y4, m1.predict(x4)):.4f}")
    print(f"R² bậc 2: {r2_score(y4, m2.predict(X2)):.4f}")

    fig_b4, ax_b4 = plt.subplots(figsize=(7, 4))
    ax_b4.scatter(x4, y4, alpha=0.4, label="data")
    order = x4.ravel().argsort()
    ax_b4.plot(x4[order], m1.predict(x4)[order], "r-", label="bậc 1")
    ax_b4.plot(x4[order], m2.predict(X2)[order], "g-", label="bậc 2")
    ax_b4.legend()
    fig_b4
    return X2, ax_b4, fig_b4, m1, m2, order, rng4, x4, y4


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - Linear Regression: mô hình baseline, dễ giải thích, dùng làm thước đo cho mô hình phức tạp hơn.
        - Luôn **scale dữ liệu** trước khi dùng L1/L2.
        - Nếu R² thấp → thử feature engineering, polynomial features, hoặc chuyển sang mô hình phi tuyến.
        - Bước tiếp theo: **Logistic Regression** — biến hồi quy thành phân loại.
        """
    )
    return


if __name__ == "__main__":
    app.run()
