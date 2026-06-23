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
        # 📗 Bài 2.2 — Logistic Regression (Phân loại)

        ## 🎯 Mục tiêu
        - Hiểu vì sao Linear Regression không dùng cho phân loại được.
        - Nắm hàm **sigmoid** và hàm mất mát **log-loss (cross-entropy)**.
        - Làm chủ các metric phân loại: accuracy, precision, recall, F1, ROC-AUC.
        - Phân loại **đa lớp** với softmax / one-vs-rest.

        ## 📐 Khi nào dùng?
        - Bài toán phân loại **nhị phân**: spam/ham, ung thư/lành tính, churn/giữ chân.
        - Khi cần **xác suất đầu ra**, không chỉ nhãn (vd: rủi ro tín dụng).
        - Là baseline cực mạnh, tuyến tính, dễ giải thích.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Trực giác — Vì sao không dùng Linear Regression?

        Giả sử ta dùng Linear Regression cho bài toán "ung thư hay không":
        - Output có thể ra `-0.3` hoặc `1.5` → không phải xác suất hợp lệ.
        - Một outlier có thể kéo cả đường thẳng đi → boundary lệch.

        **Giải pháp**: dùng hàm sigmoid để "ép" output vào khoảng `[0, 1]`:
        $$ \sigma(z) = \frac{1}{1 + e^{-z}} $$

        Với $z = \mathbf{w}^\top \mathbf{x} + b$:
        $$ P(y=1 | x) = \sigma(\mathbf{w}^\top \mathbf{x} + b) $$
        """
    )
    return


@app.cell
def __(np, plt):
    z = np.linspace(-8, 8, 200)
    sigmoid = 1 / (1 + np.exp(-z))

    fig_sig, ax_sig = plt.subplots(figsize=(7, 3.5))
    ax_sig.plot(z, sigmoid, linewidth=2)
    ax_sig.axhline(0.5, color="red", linestyle="--", alpha=0.6, label="ngưỡng 0.5")
    ax_sig.axvline(0, color="gray", linestyle=":", alpha=0.5)
    ax_sig.set_xlabel("z")
    ax_sig.set_ylabel("σ(z)")
    ax_sig.set_title("Hàm Sigmoid")
    ax_sig.legend()
    fig_sig
    return ax_sig, fig_sig, sigmoid, z


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Hàm mất mát — Log-loss (Binary Cross-Entropy)

        Tại sao không dùng MSE? Vì với sigmoid, MSE tạo ra **hàm không lồi** (nhiều cực tiểu cục bộ),
        gradient descent dễ bị mắc kẹt.

        Hàm log-loss:
        $$ J(\mathbf{w}) = -\frac{1}{m} \sum_{i=1}^{m}
        \left[ y^{(i)} \log \hat{y}^{(i)} + (1-y^{(i)}) \log(1 - \hat{y}^{(i)}) \right] $$

        Trực giác:
        - Nếu $y=1$ và $\hat y = 0.99$ → loss ≈ 0 (tốt).
        - Nếu $y=1$ và $\hat y = 0.01$ → loss → ∞ (phạt rất nặng vì sai chắc nịch).
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 3️⃣ Tự cài Logistic Regression bằng NumPy")
    return


@app.cell
def __(np):
    def sigmoid_fn(z):
        return 1 / (1 + np.exp(-z))


    def logistic_gd(X, y, lr=0.1, n_iter=2000):
        m_, n = X.shape
        w = np.zeros(n)
        history = []
        for _ in range(n_iter):
            z = X @ w
            yhat = sigmoid_fn(z)
            grad = (1 / m_) * (X.T @ (yhat - y))
            w = w - lr * grad
            eps = 1e-15
            loss = -np.mean(
                y * np.log(yhat + eps) + (1 - y) * np.log(1 - yhat + eps)
            )
            history.append(loss)
        return w, history
    return logistic_gd, sigmoid_fn


@app.cell
def __(logistic_gd, np, plt):
    # Sinh dữ liệu 2D có thể tách tuyến tính
    rng = np.random.default_rng(0)
    n_per = 100
    class0 = rng.normal(loc=[-1, -1], scale=1.0, size=(n_per, 2))
    class1 = rng.normal(loc=[2, 2], scale=1.0, size=(n_per, 2))
    X_2d = np.vstack([class0, class1])
    y_2d = np.hstack([np.zeros(n_per), np.ones(n_per)])

    # Thêm bias rồi train
    Xb = np.c_[np.ones(len(X_2d)), X_2d]
    w_hat, hist = logistic_gd(Xb, y_2d, lr=0.1, n_iter=3000)
    print("w =", w_hat.round(3))

    # Vẽ
    fig_lg, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].scatter(class0[:, 0], class0[:, 1], alpha=0.6, label="class 0")
    axs[0].scatter(class1[:, 0], class1[:, 1], alpha=0.6, label="class 1")

    # Decision boundary: w0 + w1*x1 + w2*x2 = 0
    x_vals = np.linspace(X_2d[:, 0].min(), X_2d[:, 0].max(), 100)
    y_vals = -(w_hat[0] + w_hat[1] * x_vals) / w_hat[2]
    axs[0].plot(x_vals, y_vals, "k-", label="decision boundary")
    axs[0].legend()
    axs[0].set_title("Phân loại 2D")

    axs[1].plot(hist)
    axs[1].set_xlabel("iteration")
    axs[1].set_ylabel("log-loss")
    axs[1].set_title("Hội tụ")
    fig_lg.tight_layout()
    fig_lg
    return (
        X_2d,
        Xb,
        axs,
        class0,
        class1,
        fig_lg,
        hist,
        n_per,
        rng,
        w_hat,
        x_vals,
        y_2d,
        y_vals,
    )


@app.cell
def __(mo):
    mo.md("## 4️⃣ Bài toán thực tế — Phát hiện ung thư vú")
    return


@app.cell
def __():
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report,
        roc_curve, roc_auc_score, precision_recall_curve,
    )
    return (
        LogisticRegression,
        StandardScaler,
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        load_breast_cancer,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
        train_test_split,
    )


@app.cell
def __(load_breast_cancer):
    cancer = load_breast_cancer(as_frame=True)
    X_c = cancer.data
    y_c = cancer.target          # 1=lành tính, 0=ác tính
    print("Shape:", X_c.shape)
    print("Class:", dict(zip(cancer.target_names, [int((y_c == 0).sum()), int((y_c == 1).sum())])))
    X_c.head()
    return X_c, cancer, y_c


@app.cell
def __(
    LogisticRegression,
    StandardScaler,
    X_c,
    train_test_split,
    y_c,
):
    Xtr, Xte, ytr, yte = train_test_split(
        X_c, y_c, test_size=0.2, random_state=42, stratify=y_c
    )
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    model = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr_s, ytr)
    print("Đã huấn luyện:", model)
    return Xte, Xte_s, Xtr, Xtr_s, model, scaler, yte, ytr


@app.cell
def __(Xte_s, classification_report, model, yte):
    y_pred = model.predict(Xte_s)
    y_proba = model.predict_proba(Xte_s)[:, 1]  # xác suất class 1
    print(classification_report(yte, y_pred, target_names=["malignant", "benign"]))
    return y_pred, y_proba


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Các metric phân loại

        Với confusion matrix:

        |        | Pred 0 | Pred 1 |
        |--------|--------|--------|
        | True 0 | TN     | FP     |
        | True 1 | FN     | TP     |

        - **Accuracy** = (TP+TN) / Total — chỉ tốt khi lớp **cân bằng**.
        - **Precision** = TP / (TP+FP) — "trong số dự đoán dương, bao nhiêu đúng?"
        - **Recall (sensitivity)** = TP / (TP+FN) — "trong số thực sự dương, bắt được bao nhiêu?"
        - **F1** = 2 · P·R / (P+R) — trung bình điều hoà, tốt khi cần cân bằng.

        ### Khi nào dùng metric nào?
        - **Y tế** (sàng lọc ung thư): ưu tiên **Recall cao** (không bỏ sót ca bệnh).
        - **Spam filter**: ưu tiên **Precision cao** (không gắn nhầm email quan trọng là spam).
        - **Lớp mất cân bằng** (vd: gian lận = 0.1%): nhìn **F1 / ROC-AUC**, không phải accuracy.
        """
    )
    return


@app.cell
def __(confusion_matrix, plt, sns, y_pred, yte):
    cm = confusion_matrix(yte, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["malignant", "benign"],
        yticklabels=["malignant", "benign"], ax=ax_cm,
    )
    ax_cm.set_xlabel("Dự đoán")
    ax_cm.set_ylabel("Thực tế")
    ax_cm.set_title("Confusion Matrix")
    fig_cm
    return ax_cm, cm, fig_cm


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ ROC Curve & AUC

        - **ROC** vẽ đường True Positive Rate vs False Positive Rate khi quét ngưỡng từ 0 → 1.
        - **AUC** = diện tích dưới đường ROC, ∈ [0, 1].
          - 0.5: đoán mò.
          - 1.0: hoàn hảo.
          - 0.8+ : tốt.
        - AUC bất biến với việc đổi ngưỡng → metric ổn định khi lớp mất cân bằng.
        """
    )
    return


@app.cell
def __(plt, roc_auc_score, roc_curve, y_proba, yte):
    fpr, tpr, _ = roc_curve(yte, y_proba)
    auc = roc_auc_score(yte, y_proba)

    fig_roc, ax_roc = plt.subplots(figsize=(5.5, 5))
    ax_roc.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="random")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend()
    fig_roc
    return auc, ax_roc, fig_roc, fpr, tpr


@app.cell
def __(plt, precision_recall_curve, y_proba, yte):
    prec, rec, thr = precision_recall_curve(yte, y_proba)

    fig_pr, ax_pr = plt.subplots(figsize=(5.5, 4))
    ax_pr.plot(rec, prec)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision–Recall Curve")
    fig_pr
    return ax_pr, fig_pr, prec, rec, thr


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Điều chỉnh ngưỡng quyết định

        Mặc định sklearn dùng `proba > 0.5 → class 1`. Trong nhiều bài toán, ta cần đổi ngưỡng:

        - Y tế: hạ ngưỡng xuống `0.3` để **tăng recall** (bắt nhiều ca dương tính hơn).
        - Cho vay: nâng ngưỡng lên `0.7` để **tăng precision** (chỉ duyệt khi rất chắc).
        """
    )
    return


@app.cell
def __(np, precision_score, recall_score, y_proba, yte):
    print("Threshold | Precision | Recall | F1")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        pred_t = (y_proba >= t).astype(int)
        p = precision_score(yte, pred_t, zero_division=0)
        r = recall_score(yte, pred_t)
        f1 = 2 * p * r / (p + r + 1e-9)
        print(f"   {t:.2f}   |   {p:.3f}   |  {r:.3f}  | {f1:.3f}")
    return f1, p, pred_t, r, t


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 8️⃣ Phân loại đa lớp (Multiclass)

        Logistic Regression mở rộng cho >2 lớp bằng:
        - **One-vs-Rest (OvR)**: train K mô hình nhị phân.
        - **Softmax / Multinomial**: tổng quát hoá sigmoid.

        scikit-learn tự động xử lý — chỉ cần truyền target có nhiều lớp là xong.
        """
    )
    return


@app.cell
def __(LogisticRegression, classification_report, train_test_split):
    from sklearn.datasets import load_digits
    digits = load_digits()
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(
        digits.data, digits.target, test_size=0.2, random_state=42,
    )
    multi = LogisticRegression(max_iter=2000).fit(Xd_tr, yd_tr)
    print(f"Accuracy: {multi.score(Xd_te, yd_te):.4f}")
    print(classification_report(yd_te, multi.predict(Xd_te)))
    return Xd_te, Xd_tr, digits, load_digits, multi, yd_te, yd_tr


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 9️⃣ Lớp mất cân bằng (Class imbalance)

        Khi lớp dương chỉ chiếm 1% (vd: gian lận thẻ tín dụng):

        1. **`class_weight="balanced"`** — sklearn tự cân bằng trọng số.
        2. **Resampling**:
           - SMOTE (oversample lớp thiểu số).
           - Undersample lớp đa số.
        3. **Đổi metric**: dùng F1, ROC-AUC, Precision-Recall AUC thay vì accuracy.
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
        Trên tập breast cancer, đổi `C` của `LogisticRegression` qua `0.001, 0.01, 0.1, 1, 10, 100`.
        - Quan sát accuracy train vs test.
        - C nhỏ = regularization mạnh → có chống overfit không?

        ### Bài 2
        Vẽ thử ROC của một mô hình tệ (ví dụ chỉ train 1 epoch / random output).
        AUC ≈ 0.5 trông như thế nào?

        ### Bài 3 (mất cân bằng)
        Dùng `make_classification` tạo dữ liệu với `weights=[0.95, 0.05]`. Train logistic, in:
          - Accuracy.
          - Precision, Recall, F1 cho lớp 1.
          - Lặp lại với `class_weight="balanced"`.

        ### Bài 4 (đa lớp)
        Trên tập `digits` đã train ở trên, in confusion matrix dạng heatmap. Số nào hay bị nhầm?
        """
    )
    return


@app.cell
def __(LogisticRegression, Xte_s, Xtr_s, yte, ytr):
    # ========== BÀI 1 ==========
    print("C       | train acc | test acc")
    for C in [0.001, 0.01, 0.1, 1, 10, 100]:
        m = LogisticRegression(C=C, max_iter=2000).fit(Xtr_s, ytr)
        print(f"{C:7.3f} |  {m.score(Xtr_s, ytr):.4f}  | {m.score(Xte_s, yte):.4f}")
    return C, m


@app.cell
def __(np, plt, roc_auc_score, roc_curve):
    # ========== BÀI 2 ==========
    rng2 = np.random.default_rng(7)
    y_true_b2 = rng2.integers(0, 2, 500)
    y_random  = rng2.random(500)        # output ngẫu nhiên

    fpr_r, tpr_r, _ = roc_curve(y_true_b2, y_random)
    auc_r = roc_auc_score(y_true_b2, y_random)
    fig_b2, ax_b2 = plt.subplots(figsize=(5, 4))
    ax_b2.plot(fpr_r, tpr_r, label=f"random AUC={auc_r:.3f}")
    ax_b2.plot([0, 1], [0, 1], "k--")
    ax_b2.set_title("ROC của mô hình ngẫu nhiên")
    ax_b2.legend()
    fig_b2
    return auc_r, ax_b2, fig_b2, fpr_r, rng2, tpr_r, y_random, y_true_b2


@app.cell
def __(LogisticRegression, classification_report, train_test_split):
    # ========== BÀI 3 ==========
    from sklearn.datasets import make_classification
    Xi, yi = make_classification(
        n_samples=2000, n_features=10,
        weights=[0.95, 0.05], random_state=42,
    )
    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(
        Xi, yi, test_size=0.2, random_state=42, stratify=yi
    )
    print("--- Không cân bằng ---")
    m1 = LogisticRegression(max_iter=1000).fit(Xi_tr, yi_tr)
    print(classification_report(yi_te, m1.predict(Xi_te), digits=3))

    print("--- class_weight='balanced' ---")
    m2 = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xi_tr, yi_tr)
    print(classification_report(yi_te, m2.predict(Xi_te), digits=3))
    return Xi, Xi_te, Xi_tr, m1, m2, make_classification, yi, yi_te, yi_tr


@app.cell
def __(Xd_te, confusion_matrix, multi, plt, sns, yd_te):
    # ========== BÀI 4 ==========
    cm_d = confusion_matrix(yd_te, multi.predict(Xd_te))
    fig_b4, ax_b4 = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm_d, annot=True, fmt="d", cmap="Blues", ax=ax_b4)
    ax_b4.set_xlabel("Dự đoán")
    ax_b4.set_ylabel("Thực tế")
    ax_b4.set_title("Confusion Matrix — Digits")
    fig_b4
    return ax_b4, cm_d, fig_b4


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - Logistic Regression = Linear Regression + Sigmoid + Log-loss.
        - Mặc dù đơn giản, nó là **baseline cực mạnh**, đặc biệt khi feature đã được chuẩn hoá.
        - Đừng chỉ nhìn accuracy — luôn nhìn confusion matrix và precision/recall theo từng lớp.
        - Bước tiếp theo: **KNN** — mô hình phi tuyến đầu tiên, không cần huấn luyện.
        """
    )
    return


if __name__ == "__main__":
    app.run()
