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
        # 🤖 Bài 6 — Giới thiệu Neural Network

        ## 🎯 Mục tiêu
        - Hiểu cấu trúc **perceptron** và **multi-layer perceptron (MLP)**.
        - Nắm khái niệm **forward pass**, **loss function**, **backpropagation**.
        - Tự cài neural network đơn giản bằng NumPy.
        - Dùng `MLPClassifier` / `MLPRegressor` của sklearn.
        - Biết khi nào nên chuyển sang Deep Learning framework (**PyTorch**).

        ## 📐 Neural Network trong bức tranh ML
        - Phần 2–5 ta học các mô hình **cổ điển** (linear, tree, SVM...).
        - Neural Network = nền tảng của **Deep Learning**.
        - Với dữ liệu bảng (tabular): XGBoost thường vẫn tốt hơn NN.
        - Với ảnh, text, audio, video: **Deep Learning thắng tuyệt đối**.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Perceptron — neuron nhân tạo

        Một neuron nhận input $\mathbf{x}$, tính:
        $$ z = \mathbf{w}^\top \mathbf{x} + b $$
        $$ a = \sigma(z) $$

        Trong đó $\sigma$ là **hàm kích hoạt** (activation function).

        ### Các hàm kích hoạt phổ biến:

        | Hàm | Công thức | Khi nào dùng |
        |---|---|---|
        | **Sigmoid** | $\frac{1}{1+e^{-z}}$ | Output layer (nhị phân) |
        | **Tanh** | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | Hidden layer (cũ) |
        | **ReLU** | $\max(0, z)$ | Hidden layer (**mặc định**) |
        | **Softmax** | $\frac{e^{z_i}}{\sum e^{z_j}}$ | Output layer (đa lớp) |
        """
    )
    return


@app.cell
def __(np, plt):
    z = np.linspace(-5, 5, 200)

    fig_act, axs = plt.subplots(1, 3, figsize=(13, 3.5))
    axs[0].plot(z, 1 / (1 + np.exp(-z)))
    axs[0].set_title("Sigmoid")
    axs[0].axhline(0.5, color="gray", linestyle="--", alpha=0.5)

    axs[1].plot(z, np.tanh(z))
    axs[1].set_title("Tanh")
    axs[1].axhline(0, color="gray", linestyle="--", alpha=0.5)

    axs[2].plot(z, np.maximum(0, z))
    axs[2].set_title("ReLU")

    for ax in axs:
        ax.set_xlabel("z")
        ax.grid(True, alpha=0.3)
    fig_act.tight_layout()
    fig_act
    return ax, axs, fig_act, z


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Multi-Layer Perceptron (MLP)

        Xếp nhiều layer neuron lại:
        ```
        Input (d features)
          → Hidden Layer 1 (h₁ neurons, ReLU)
          → Hidden Layer 2 (h₂ neurons, ReLU)
          → ...
          → Output Layer (k neurons, softmax/sigmoid)
        ```

        ### Thuật ngữ:
        - **Input layer**: nhận dữ liệu (không tính là "layer" thật sự).
        - **Hidden layers**: các layer ẩn, nơi mô hình học biểu diễn.
        - **Output layer**: cho ra dự đoán cuối cùng.
        - **Depth**: số hidden layers (deep = nhiều layer).
        - **Width**: số neuron mỗi layer.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 3️⃣ Forward Pass & Loss

        ### Forward pass:
        Dữ liệu đi từ input → qua từng layer → ra output.

        ### Loss function:
        - **Phân loại nhị phân**: Binary Cross-Entropy.
        - **Phân loại đa lớp**: Categorical Cross-Entropy.
        - **Hồi quy**: MSE.

        ### Backpropagation:
        Tính gradient của loss theo từng trọng số bằng **chain rule**, rồi cập nhật:
        $$ w \leftarrow w - \alpha \frac{\partial L}{\partial w} $$

        Đây chính là **Gradient Descent** nhưng áp dụng cho mạng nhiều layer.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 4️⃣ Tự cài Neural Network 2 layer bằng NumPy")
    return


@app.cell
def __(np):
    class SimpleNN:
        """Neural Network 2 layer: input → hidden (ReLU) → output (sigmoid)."""

        def __init__(self, n_input, n_hidden, n_output, lr=0.01):
            rng = np.random.default_rng(42)
            # He initialization
            self.W1 = rng.normal(0, np.sqrt(2 / n_input), (n_input, n_hidden))
            self.b1 = np.zeros(n_hidden)
            self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_output))
            self.b2 = np.zeros(n_output)
            self.lr = lr

        def relu(self, z):
            return np.maximum(0, z)

        def relu_grad(self, z):
            return (z > 0).astype(float)

        def sigmoid(self, z):
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

        def forward(self, X):
            self.z1 = X @ self.W1 + self.b1
            self.a1 = self.relu(self.z1)
            self.z2 = self.a1 @ self.W2 + self.b2
            self.a2 = self.sigmoid(self.z2)
            return self.a2

        def compute_loss(self, y, y_hat):
            eps = 1e-15
            y_hat = np.clip(y_hat, eps, 1 - eps)
            return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

        def backward(self, X, y):
            m = len(y)
            y = y.reshape(-1, 1)

            # Output layer gradient
            dz2 = self.a2 - y                          # (m, 1)
            dW2 = (1 / m) * self.a1.T @ dz2
            db2 = (1 / m) * dz2.sum(axis=0)

            # Hidden layer gradient
            dz1 = (dz2 @ self.W2.T) * self.relu_grad(self.z1)
            dW1 = (1 / m) * X.T @ dz1
            db1 = (1 / m) * dz1.sum(axis=0)

            # Update
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

        def fit(self, X, y, epochs=500):
            losses = []
            for _ in range(epochs):
                y_hat = self.forward(X)
                loss = self.compute_loss(y, y_hat)
                losses.append(loss)
                self.backward(X, y)
            return losses

        def predict(self, X):
            return (self.forward(X) >= 0.5).astype(int).ravel()
    return (SimpleNN,)


@app.cell
def __(SimpleNN, np, plt):
    # Test trên XOR — bài toán mà perceptron đơn không giải được
    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y_xor = np.array([0, 1, 1, 0], dtype=float)

    nn = SimpleNN(n_input=2, n_hidden=8, n_output=1, lr=0.5)
    losses = nn.fit(X_xor, y_xor, epochs=2000)

    print("Predictions:", nn.predict(X_xor))
    print("Expected   :", y_xor.astype(int))

    fig_xor, ax_xor = plt.subplots(figsize=(7, 3.5))
    ax_xor.plot(losses)
    ax_xor.set_xlabel("Epoch")
    ax_xor.set_ylabel("Loss")
    ax_xor.set_title("XOR — Neural Network training")
    fig_xor
    return X_xor, ax_xor, fig_xor, losses, nn, y_xor


@app.cell
def __(mo):
    mo.md(
        r"""
        XOR là bài toán **không tuyến tính** — Logistic Regression / Perceptron đơn không giải được.
        Nhưng chỉ cần 1 hidden layer với vài neuron là NN giải được dễ dàng.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 5️⃣ MLPClassifier trong scikit-learn")
    return


@app.cell
def __():
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.datasets import load_digits, load_breast_cancer
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report
    return (
        MLPClassifier,
        MLPRegressor,
        Pipeline,
        StandardScaler,
        classification_report,
        cross_val_score,
        load_breast_cancer,
        load_digits,
        train_test_split,
    )


@app.cell
def __(
    MLPClassifier,
    Pipeline,
    StandardScaler,
    classification_report,
    load_digits,
    train_test_split,
):
    digits = load_digits()
    Xtr, Xte, ytr, yte = train_test_split(
        digits.data, digits.target, test_size=0.2,
        random_state=42, stratify=digits.target,
    )

    pipe_mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp",    MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            max_iter=300,
            random_state=42,
        )),
    ])
    pipe_mlp.fit(Xtr, ytr)
    print(f"Test accuracy: {pipe_mlp.score(Xte, yte):.4f}")
    print(classification_report(yte, pipe_mlp.predict(Xte)))
    return Xte, Xtr, digits, pipe_mlp, yte, ytr


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Tham số quan trọng của MLPClassifier

        | Tham số | Ý nghĩa | Giá trị thường dùng |
        |---|---|---|
        | `hidden_layer_sizes` | Kiến trúc mạng | `(100,)`, `(128, 64)`, `(256, 128, 64)` |
        | `activation` | Hàm kích hoạt | `"relu"` (mặc định, tốt nhất) |
        | `solver` | Thuật toán tối ưu | `"adam"` (mặc định, tốt nhất) |
        | `learning_rate_init` | Learning rate | 0.001 (mặc định) |
        | `batch_size` | Mini-batch size | `"auto"` hoặc 32, 64, 128 |
        | `max_iter` | Số epoch tối đa | 200–1000 |
        | `early_stopping` | Dừng sớm | `True` (khuyến khích) |
        | `alpha` | L2 regularization | 0.0001 (mặc định) |

        ### Mẹo:
        - **Luôn scale dữ liệu** (StandardScaler) — NN rất nhạy với scale.
        - Bắt đầu với `(100,)`, tăng dần nếu cần.
        - Dùng `early_stopping=True` để tránh overfit.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 7️⃣ Quan sát quá trình training")
    return


@app.cell
def __(MLPClassifier, StandardScaler, Xte, Xtr, plt, yte, ytr):
    sc = StandardScaler().fit(Xtr)
    Xtr_s = sc.transform(Xtr)
    Xte_s = sc.transform(Xte)

    mlp_v = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=500, random_state=42,
        early_stopping=True, validation_fraction=0.1,
    )
    mlp_v.fit(Xtr_s, ytr)

    fig_lc, ax_lc = plt.subplots(figsize=(7, 3.5))
    ax_lc.plot(mlp_v.loss_curve_, label="train loss")
    if hasattr(mlp_v, "validation_scores_"):
        ax_lc.plot(mlp_v.validation_scores_, label="val accuracy")
    ax_lc.set_xlabel("Epoch")
    ax_lc.set_title(f"MLP training — stopped at iter {mlp_v.n_iter_}")
    ax_lc.legend()
    fig_lc
    return Xte_s, Xtr_s, ax_lc, fig_lc, mlp_v, sc


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 8️⃣ So sánh MLP với các mô hình khác
        """
    )
    return


@app.cell
def __(
    MLPClassifier,
    Pipeline,
    StandardScaler,
    cross_val_score,
    digits,
    pd,
    plt,
    sns,
):
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC

    models = {
        "MLP (128,64)": Pipeline([
            ("sc", StandardScaler()),
            ("clf", MLPClassifier((128, 64), max_iter=300, random_state=42)),
        ]),
        "RF-200": RandomForestClassifier(200, random_state=42, n_jobs=-1),
        "GradBoost": GradientBoostingClassifier(100, random_state=42),
        "SVM-RBF": Pipeline([
            ("sc", StandardScaler()),
            ("clf", SVC(C=10, gamma="scale")),
        ]),
    }

    results = {}
    for name, m in models.items():
        sc_ = cross_val_score(m, digits.data, digits.target, cv=5, n_jobs=-1)
        results[name] = sc_
        print(f"{name:15s}: {sc_.mean():.4f} ± {sc_.std():.4f}")

    fig_cmp, ax_cmp = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=pd.DataFrame(results), ax=ax_cmp)
    ax_cmp.set_ylabel("Accuracy")
    ax_cmp.set_title("Digits — MLP vs Classical ML")
    fig_cmp
    return (
        GradientBoostingClassifier,
        RandomForestClassifier,
        SVC,
        ax_cmp,
        fig_cmp,
        m,
        models,
        name,
        results,
        sc_,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 9️⃣ Khi nào dùng Neural Network?

        ### ✅ Dùng NN khi:
        - Dữ liệu **rất lớn** (>100k mẫu) — NN scale tốt.
        - Dữ liệu **phi cấu trúc**: ảnh, text, audio, video.
        - Cần **biểu diễn phức tạp** mà mô hình cổ điển không bắt được.

        ### ❌ Tránh NN khi:
        - Dữ liệu **nhỏ** (<1000 mẫu) — dễ overfit, RF/XGBoost tốt hơn.
        - Dữ liệu **bảng** (tabular) — XGBoost/LightGBM thường thắng.
        - Cần **giải thích** mô hình — NN là hộp đen.
        - Tài nguyên tính toán hạn chế.

        ### Bước tiếp theo (khóa Deep Learning):
        - **PyTorch**: framework chính — linh hoạt, phổ biến nhất hiện nay (70-80% thị phần).
        - **CNN** (Convolutional): cho ảnh.
        - **RNN / Transformer**: cho text, chuỗi thời gian.

        ### TensorFlow — những phần vẫn còn hữu ích (nên biết):
        | Thành phần | Tại sao vẫn đáng học |
        |---|---|
        | **TensorBoard** | Công cụ visualize training tuyệt vời — dùng được với cả PyTorch |
        | **TF Lite / LiteRT** | Deploy model lên mobile / edge device (Android, IoT) |
        | **TensorFlow.js** | Chạy model trực tiếp trên trình duyệt |
        | **TF Serving + TFX** | Production ML pipeline, model serving ở scale lớn |
        | **Keras 3** (multi-backend) | API cao cấp, chạy trên cả PyTorch/JAX/TF — prototyping nhanh |
        | **tf.data** | Pipeline xử lý dữ liệu hiệu quả cho dataset lớn |

        > ⚠️ **Không cần học**: TF 1.x sessions/placeholders, `tf.estimator`,
        > `tf.contrib` — đã bị loại bỏ hoặc không còn ai dùng.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 🔟 MLP cho hồi quy
        """
    )
    return


@app.cell
def __(MLPRegressor, Pipeline, StandardScaler, cross_val_score, np):
    from sklearn.datasets import fetch_california_housing

    cal = fetch_california_housing()
    pipe_reg = Pipeline([
        ("sc",  StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(128, 64),
            max_iter=500, random_state=42,
            early_stopping=True,
        )),
    ])
    rmse = -cross_val_score(
        pipe_reg, cal.data, cal.target, cv=5,
        scoring="neg_root_mean_squared_error",
    )
    r2 = cross_val_score(pipe_reg, cal.data, cal.target, cv=5, scoring="r2")
    print(f"MLP Regressor — RMSE: {rmse.mean():.4f} | R²: {r2.mean():.4f}")
    return cal, fetch_california_housing, pipe_reg, r2, rmse


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        ### Bài 1
        Trên breast cancer, tune `hidden_layer_sizes` qua:
        `[(50,), (100,), (100, 50), (128, 64, 32)]`. Mô hình nào tốt nhất?

        ### Bài 2
        So sánh `activation='relu'` vs `'tanh'` vs `'logistic'` trên digits.
        Vì sao ReLU thường tốt hơn?

        ### Bài 3
        Trên digits, vẽ learning curve (train size vs accuracy) cho MLP.
        Mô hình có overfit không? `early_stopping` giúp gì?

        ### Bài 4 (tự cài)
        Mở rộng class `SimpleNN` ở trên để hỗ trợ **2 hidden layers**.
        Test trên make_moons. Vẽ decision boundary.
        """
    )
    return


@app.cell
def __(MLPClassifier, Pipeline, StandardScaler, cross_val_score):
    # ========== BÀI 1 ==========
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer()
    print("hidden_layer_sizes | accuracy")
    for arch in [(50,), (100,), (100, 50), (128, 64, 32)]:
        pipe_b1 = Pipeline([
            ("sc", StandardScaler()),
            ("mlp", MLPClassifier(arch, max_iter=500, random_state=42)),
        ])
        sc_b1 = cross_val_score(pipe_b1, bc.data, bc.target, cv=5)
        print(f"  {str(arch):15s} | {sc_b1.mean():.4f} ± {sc_b1.std():.4f}")
    return arch, bc, load_breast_cancer, pipe_b1, sc_b1


@app.cell
def __(MLPClassifier, Pipeline, StandardScaler, cross_val_score, digits):
    # ========== BÀI 2 ==========
    print("activation | accuracy")
    for act in ["relu", "tanh", "logistic"]:
        pipe_b2 = Pipeline([
            ("sc", StandardScaler()),
            ("mlp", MLPClassifier((128, 64), activation=act,
                                  max_iter=300, random_state=42)),
        ])
        sc_b2 = cross_val_score(pipe_b2, digits.data, digits.target, cv=5)
        print(f"  {act:10s} | {sc_b2.mean():.4f} ± {sc_b2.std():.4f}")
    return act, pipe_b2, sc_b2


@app.cell
def __(MLPClassifier, Pipeline, StandardScaler, digits, np, plt):
    # ========== BÀI 3 ==========
    from sklearn.model_selection import learning_curve

    pipe_b3 = Pipeline([
        ("sc", StandardScaler()),
        ("mlp", MLPClassifier((128, 64), max_iter=300,
                              early_stopping=True, random_state=42)),
    ])
    sizes, tr_sc, te_sc = learning_curve(
        pipe_b3, digits.data, digits.target,
        cv=5, train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1,
    )
    fig_b3, ax_b3 = plt.subplots(figsize=(7, 4))
    ax_b3.plot(sizes, tr_sc.mean(1), "o-", label="train")
    ax_b3.plot(sizes, te_sc.mean(1), "o-", label="test")
    ax_b3.set_xlabel("Training size")
    ax_b3.set_ylabel("Accuracy")
    ax_b3.set_title("MLP Learning Curve")
    ax_b3.legend()
    fig_b3
    return ax_b3, fig_b3, learning_curve, pipe_b3, sizes, te_sc, tr_sc


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - Neural Network = nhiều layer neuron + activation phi tuyến + backpropagation.
        - **ReLU** + **Adam** + **StandardScaler** = combo mặc định.
        - Với dữ liệu bảng nhỏ/vừa: XGBoost thường vẫn tốt hơn.
        - Với dữ liệu lớn / phi cấu trúc: NN/Deep Learning là vua.
        - Đây là **bước đệm** — để đi sâu hơn, hãy chuyển sang khóa **Deep Learning với PyTorch**.

        ---
        ## 🎓 Kết thúc khoá học!

        Bạn đã đi qua toàn bộ nền tảng Machine Learning:
        1. ✅ Prerequisites (NumPy, Pandas, Visualization)
        2. ✅ Supervised Learning (6 thuật toán)
        3. ✅ Unsupervised Learning (K-Means, PCA)
        4. ✅ Model Evaluation & Tuning
        5. ✅ Pipeline, Feature Engineering, Ensemble
        6. ✅ Neural Network

        **Bước tiếp theo**: làm bài tập tổng hợp ở `07_exercises/` và bắt đầu
        làm project thực tế trên Kaggle!
        """
    )
    return


if __name__ == "__main__":
    app.run()
