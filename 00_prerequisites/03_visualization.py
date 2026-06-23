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

    sns.set_theme(style="whitegrid", context="notebook")
    return mo, np, pd, plt, sns


@app.cell
def __(mo):
    mo.md(
        r"""
        # 📘 Bài 3 — Trực quan hoá dữ liệu với Matplotlib & Seaborn

        ## 🎯 Mục tiêu
        - Hiểu cấu trúc `Figure / Axes` của Matplotlib.
        - Vẽ được các biểu đồ phổ biến: line, bar, scatter, histogram, boxplot, heatmap.
        - Dùng Seaborn để vẽ biểu đồ thống kê **nhanh hơn, đẹp hơn**.

        ## 🤔 Vì sao quan trọng cho ML?
        Trước khi mô hình hoá, bạn **phải nhìn vào dữ liệu** (EDA — Exploratory Data Analysis):
        - Phân phối có lệch không? Có outlier không?
        - Các đặc trưng có tương quan với nhau không?
        - Mục tiêu (target) có cân bằng không?

        Một biểu đồ tốt = tiết kiệm hàng giờ debug mô hình.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Matplotlib — nền móng

        Mọi thư viện vẽ trong Python (Seaborn, Pandas plot...) đều xây trên Matplotlib.

        Cấu trúc:
        - **Figure** = tờ giấy.
        - **Axes** = vùng vẽ trên tờ giấy (1 figure có thể chứa nhiều axes).
        """
    )
    return


@app.cell
def __(np, plt):
    x = np.linspace(0, 2 * np.pi, 100)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x, np.sin(x), label="sin(x)", color="tab:blue")
    ax.plot(x, np.cos(x), label="cos(x)", color="tab:orange", linestyle="--")
    ax.set_title("Đồ thị sin & cos")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig
    return ax, fig, x


@app.cell
def __(np, plt):
    # Subplots — nhiều biểu đồ trong 1 figure
    fig2, axes = plt.subplots(1, 2, figsize=(10, 3))
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, 1000)

    axes[0].hist(data, bins=30, color="steelblue", edgecolor="white")
    axes[0].set_title("Histogram")

    axes[1].boxplot(data, vert=False)
    axes[1].set_title("Boxplot")
    fig2.tight_layout()
    fig2
    return axes, data, fig2, rng


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Các loại biểu đồ phổ biến cần biết

        | Biểu đồ | Khi nào dùng |
        |---------|--------------|
        | **Line** | Dữ liệu theo thời gian / chuỗi liên tục |
        | **Bar** | So sánh giữa các nhóm |
        | **Scatter** | Quan hệ giữa 2 biến số liên tục |
        | **Histogram** | Phân phối của 1 biến số |
        | **Boxplot** | Phân phối + outlier theo nhóm |
        | **Heatmap** | Ma trận tương quan / confusion matrix |
        | **Pairplot** | Nhìn tổng quan tất cả cặp đặc trưng |
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 3️⃣ Seaborn — viết ít, đẹp hơn")
    return


@app.cell
def __(pd, sns):
    tips = sns.load_dataset("tips")  # dataset có sẵn trong seaborn
    print(tips.head())
    print("Shape:", tips.shape)
    return (tips,)


@app.cell
def __(plt, sns, tips):
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    sns.scatterplot(
        data=tips, x="total_bill", y="tip",
        hue="sex", style="time", size="size",
        ax=ax3, alpha=0.8
    )
    ax3.set_title("Tiền tip theo hoá đơn")
    fig3
    return ax3, fig3


@app.cell
def __(plt, sns, tips):
    # Histogram + KDE — phân phối
    fig4, ax4 = plt.subplots(figsize=(7, 3.5))
    sns.histplot(data=tips, x="total_bill", hue="sex",
                 kde=True, element="step", ax=ax4)
    ax4.set_title("Phân phối hoá đơn theo giới tính")
    fig4
    return ax4, fig4


@app.cell
def __(plt, sns, tips):
    # Boxplot — outlier theo nhóm
    fig5, ax5 = plt.subplots(figsize=(7, 3.5))
    sns.boxplot(data=tips, x="day", y="total_bill", hue="smoker", ax=ax5)
    ax5.set_title("Hoá đơn theo ngày & hút thuốc")
    fig5
    return ax5, fig5


@app.cell
def __(plt, sns, tips):
    # Violin = box + density
    fig6, ax6 = plt.subplots(figsize=(7, 3.5))
    sns.violinplot(data=tips, x="day", y="tip", inner="quartile", ax=ax6)
    ax6.set_title("Phân phối tip theo ngày")
    fig6
    return ax6, fig6


@app.cell
def __(plt, sns, tips):
    # Heatmap tương quan — kỹ thuật EDA quen thuộc
    corr = tips.select_dtypes("number").corr()
    fig7, ax7 = plt.subplots(figsize=(5, 4))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0,
                fmt=".2f", square=True, ax=ax7)
    ax7.set_title("Ma trận tương quan")
    fig7
    return ax7, corr, fig7


@app.cell
def __(sns, tips):
    # Pairplot — nhìn tất cả cặp đặc trưng cùng lúc
    g = sns.pairplot(tips, hue="sex", corner=True, diag_kind="kde", height=2)
    g.fig.suptitle("Pairplot", y=1.02)
    g.fig
    return (g,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Mẹo chuyên nghiệp

        - Luôn đặt `figsize` để hình không quá to/nhỏ.
        - Đặt **title, xlabel, ylabel** đầy đủ.
        - Dùng `palette="viridis"` cho biến số liên tục, `"Set2"` cho biến phân loại.
        - Dùng `plt.tight_layout()` để chữ không bị cắt.
        - Lưu hình: `fig.savefig("hinh.png", dpi=150, bbox_inches="tight")`.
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
        Dùng dataset `iris` của seaborn (`sns.load_dataset("iris")`):
          1. Vẽ histogram của `sepal_length`.
          2. Vẽ scatter `sepal_length` vs `petal_length`, tô màu theo `species`.

        ### Bài 2
        Vẽ heatmap tương quan của các cột số trong `iris`. Cặp đặc trưng nào tương quan mạnh nhất?

        ### Bài 3
        Dùng dataset `titanic` của seaborn:
          - Vẽ bar chart **tỷ lệ sống sót theo `class` và `sex`** (gợi ý: `sns.barplot`).

        ### Bài 4
        Tạo một figure 2×2 chứa 4 biểu đồ khác nhau từ dataset bất kỳ. Đặt `tight_layout`.
        """
    )
    return


@app.cell
def __(plt, sns):
    # ========== BÀI 1 ==========
    iris = sns.load_dataset("iris")

    fig_b1, axes_b1 = plt.subplots(1, 2, figsize=(11, 3.5))
    sns.histplot(data=iris, x="sepal_length", bins=20, ax=axes_b1[0])
    axes_b1[0].set_title("Histogram sepal_length")

    sns.scatterplot(data=iris, x="sepal_length", y="petal_length",
                    hue="species", ax=axes_b1[1])
    axes_b1[1].set_title("Sepal vs Petal length")
    fig_b1.tight_layout()
    fig_b1
    return axes_b1, fig_b1, iris


@app.cell
def __(iris, plt, sns):
    # ========== BÀI 2 ==========
    corr_iris = iris.select_dtypes("number").corr()
    fig_b2, ax_b2 = plt.subplots(figsize=(5, 4))
    sns.heatmap(corr_iris, annot=True, cmap="coolwarm",
                center=0, fmt=".2f", ax=ax_b2)
    ax_b2.set_title("Iris correlation")
    fig_b2
    return ax_b2, corr_iris, fig_b2


@app.cell
def __(plt, sns):
    # ========== BÀI 3 ==========
    titanic_sns = sns.load_dataset("titanic")
    fig_b3, ax_b3 = plt.subplots(figsize=(6, 3.5))
    sns.barplot(data=titanic_sns, x="class", y="survived",
                hue="sex", ax=ax_b3)
    ax_b3.set_title("Tỷ lệ sống sót theo hạng vé & giới tính")
    ax_b3.set_ylabel("P(sống sót)")
    fig_b3
    return ax_b3, fig_b3, titanic_sns


@app.cell
def __(plt, sns, tips):
    # ========== BÀI 4 ==========
    fig_b4, axs = plt.subplots(2, 2, figsize=(11, 7))
    sns.histplot(tips["total_bill"], bins=20, ax=axs[0, 0])
    axs[0, 0].set_title("Hist: total_bill")

    sns.boxplot(data=tips, x="day", y="tip", ax=axs[0, 1])
    axs[0, 1].set_title("Box: tip theo ngày")

    sns.scatterplot(data=tips, x="total_bill", y="tip",
                    hue="time", ax=axs[1, 0])
    axs[1, 0].set_title("Scatter")

    sns.countplot(data=tips, x="day", hue="sex", ax=axs[1, 1])
    axs[1, 1].set_title("Count: số khách theo ngày")
    fig_b4.tight_layout()
    fig_b4
    return axs, fig_b4


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - Matplotlib = nền móng, kiểm soát tận răng.
        - Seaborn = nhanh + đẹp + tích hợp với Pandas DataFrame.
        - 3 biểu đồ EDA bắt buộc: **histogram, scatter, heatmap-correlation**.

        Đến đây bạn đã đủ nền tảng (NumPy + Pandas + Visualization) để bắt đầu vào ML thật sự.
        Bước tiếp theo: **Phần 1 — Giới thiệu Machine Learning**.
        """
    )
    return


if __name__ == "__main__":
    app.run()
