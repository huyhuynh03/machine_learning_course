import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def __():
    import marimo as mo
    import numpy as np
    import pandas as pd
    return mo, np, pd


@app.cell
def __(mo):
    mo.md(
        r"""
        # 📘 Bài 2 — Pandas: Xử lý dữ liệu dạng bảng

        ## 🎯 Mục tiêu
        - Hiểu hai cấu trúc cốt lõi: **Series** (1D) và **DataFrame** (2D).
        - Đọc/ghi CSV, Excel.
        - Lọc, sắp xếp, group, join — những việc làm ~70% thời gian của data scientist.
        - Xử lý giá trị thiếu (NaN) — chuẩn bị dữ liệu cho ML.

        ## 🤔 Vì sao Pandas quan trọng?
        Trong thực tế, dữ liệu thường ở dạng **CSV / Excel / SQL**, không phải mảng số sạch sẽ.
        Bạn cần Pandas để:

        - Đọc dữ liệu thô.
        - Làm sạch (xử lý NaN, duplicate, outlier).
        - Tạo feature mới.
        - Cuối cùng đưa vào scikit-learn dưới dạng `X, y`.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 1️⃣ Series — mảng 1 chiều có chỉ mục")
    return


@app.cell
def __(pd):
    s = pd.Series([10, 20, 30, 40], index=["a", "b", "c", "d"], name="diem")
    print(s)
    print("Truy cập theo nhãn :", s["b"])
    print("Truy cập theo vị trí:", s.iloc[1])
    print("Mean:", s.mean(), "| Sum:", s.sum())
    return (s,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ DataFrame — bảng 2D có nhãn cột & nhãn hàng

        Đây là cấu trúc bạn dùng **99% thời gian** trong Pandas.
        """
    )
    return


@app.cell
def __(pd):
    df = pd.DataFrame({
        "ten":     ["An", "Bình", "Chi", "Dũng", "Em"],
        "tuoi":    [22, 25, 23, 30, 28],
        "thanh_pho": ["HN", "HCM", "HN", "ĐN", "HCM"],
        "luong":   [12.0, 18.5, 15.0, 25.0, 20.0],
    })
    df
    return (df,)


@app.cell
def __(df):
    # Khám phá nhanh dữ liệu
    print("shape :", df.shape)
    print("columns:", list(df.columns))
    print("dtypes :\n", df.dtypes, sep="")
    df.describe()  # thống kê cột số
    return


@app.cell
def __(df):
    df.info()
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 3️⃣ Đọc / ghi file

        ```python
        df = pd.read_csv("data.csv")
        df = pd.read_excel("data.xlsx")
        df.to_csv("out.csv", index=False)
        ```

        Ví dụ thực tế: load tập **Titanic** từ URL công khai.
        """
    )
    return


@app.cell
def __(pd):
    URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    try:
        titanic = pd.read_csv(URL)
        loaded = True
    except Exception as e:
        print("Không tải được dữ liệu (có thể do mạng):", e)
        # fallback dữ liệu mẫu
        titanic = pd.DataFrame({
            "PassengerId": [1, 2, 3],
            "Survived": [0, 1, 1],
            "Pclass": [3, 1, 3],
            "Sex": ["male", "female", "female"],
            "Age": [22.0, 38.0, 26.0],
            "Fare": [7.25, 71.28, 7.92],
        })
        loaded = False
    print("Loaded online:", loaded, "| shape:", titanic.shape)
    titanic.head()
    return URL, loaded, titanic


@app.cell
def __(mo):
    mo.md("## 4️⃣ Chọn cột / hàng / lọc điều kiện")
    return


@app.cell
def __(titanic):
    # Chọn cột
    print(titanic["Age"].head())                # 1 cột → Series
    titanic[["Sex", "Age", "Fare"]].head()      # nhiều cột → DataFrame
    return


@app.cell
def __(titanic):
    # .loc  -> theo NHÃN  (label)
    # .iloc -> theo VỊ TRÍ (integer)
    print("loc:\n", titanic.loc[0:2, ["Sex", "Age"]])
    print("iloc:\n", titanic.iloc[0:3, [4, 5]])
    return


@app.cell
def __(titanic):
    # Lọc theo điều kiện (boolean indexing)
    sub = titanic[(titanic["Age"] > 30) & (titanic["Sex"] == "female")]
    print("Phụ nữ trên 30 tuổi:", len(sub))
    sub.head()
    return (sub,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Xử lý giá trị thiếu (NaN)

        Bước cực kỳ quan trọng trước khi đưa vào mô hình ML.
        """
    )
    return


@app.cell
def __(titanic):
    print("Số NaN mỗi cột:")
    print(titanic.isna().sum())
    return


@app.cell
def __(titanic):
    # 3 chiến lược thường dùng:
    # 1) Xoá hàng / cột có NaN
    df_drop = titanic.dropna(subset=["Age"])
    print("Sau dropna Age:", df_drop.shape)

    # 2) Điền giá trị (mean / median / 'Unknown')
    df_fill = titanic.copy()
    df_fill["Age"] = df_fill["Age"].fillna(df_fill["Age"].median())
    print("NaN còn lại ở Age:", df_fill["Age"].isna().sum())

    # 3) Forward / backward fill (thường dùng với time-series)
    # df_fill.ffill() / df_fill.bfill()
    return df_drop, df_fill


@app.cell
def __(mo):
    mo.md("## 6️⃣ Thêm cột / biến đổi cột")
    return


@app.cell
def __(df_fill):
    df2 = df_fill.copy()
    df2["IsChild"] = df2["Age"] < 18
    df2["FareLog"] = (df2["Fare"] + 1).map(lambda x: round(float(x) ** 0.5, 2))
    df2[["Age", "IsChild", "Fare", "FareLog"]].head()
    return (df2,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ GroupBy — phân nhóm & tổng hợp

        Đây là sức mạnh thật sự của Pandas. Cú pháp **split → apply → combine**.
        """
    )
    return


@app.cell
def __(titanic):
    # Tỷ lệ sống sót theo giới tính
    by_sex = titanic.groupby("Sex")["Survived"].mean().round(3)
    print(by_sex)
    return (by_sex,)


@app.cell
def __(titanic):
    # Group nhiều cột + nhiều phép tổng hợp
    agg = (
        titanic.groupby(["Sex", "Pclass"])
        .agg(survival_rate=("Survived", "mean"),
             count=("Survived", "size"),
             avg_fare=("Fare", "mean"))
        .round(2)
    )
    agg
    return (agg,)


@app.cell
def __(mo):
    mo.md("## 8️⃣ Sắp xếp & Giá trị duy nhất")
    return


@app.cell
def __(titanic):
    print(titanic.sort_values("Fare", ascending=False).head(3)[["Sex", "Age", "Fare"]])
    print("Pclass duy nhất:", titanic["Pclass"].unique())
    print("Đếm:", titanic["Pclass"].value_counts().to_dict())
    return


@app.cell
def __(mo):
    mo.md("## 9️⃣ Join / Merge / Concat")
    return


@app.cell
def __(pd):
    customers = pd.DataFrame({"id": [1, 2, 3], "name": ["A", "B", "C"]})
    orders    = pd.DataFrame({"id": [1, 1, 2, 4], "amount": [100, 50, 80, 200]})

    inner = pd.merge(customers, orders, on="id", how="inner")
    left  = pd.merge(customers, orders, on="id", how="left")
    print("INNER JOIN:\n", inner)
    print("LEFT JOIN:\n", left)
    return customers, inner, left, orders


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 🔟 Encoding cho ML

        Mô hình ML chỉ ăn được số. Hai cách phổ biến:
        - **Label Encoding**: gán số nguyên (0,1,2...) — dùng cho cây quyết định.
        - **One-hot Encoding**: tạo cột nhị phân — dùng cho mô hình tuyến tính.
        """
    )
    return


@app.cell
def __(pd, titanic):
    # One-hot bằng pd.get_dummies (cách nhanh nhất)
    df_oh = pd.get_dummies(titanic[["Sex", "Pclass"]],
                           columns=["Sex", "Pclass"], drop_first=True)
    df_oh.head()
    return (df_oh,)


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## 🏋️ Bài tập thực hành

        ### Bài 1
        Dùng tập Titanic, tính **tuổi trung bình** của hành khách **sống sót** vs **không sống sót**.

        ### Bài 2
        Tạo cột mới `FamilySize = SibSp + Parch + 1`. Tính tỷ lệ sống sót theo `FamilySize`.

        ### Bài 3
        Vẽ bảng pivot: hàng là `Pclass`, cột là `Sex`, giá trị là tỷ lệ sống sót.
        Gợi ý: `pd.pivot_table(...)` hoặc `groupby + unstack`.

        ### Bài 4
        Chuẩn bị tập dữ liệu sẵn sàng cho ML:
          - Bỏ cột `Name`, `Ticket`, `Cabin`, `PassengerId`.
          - Điền NaN cho `Age` bằng median, `Embarked` bằng mode.
          - One-hot cho `Sex`, `Embarked`.
          - In `X.shape, y.shape` (với `y = Survived`).
        """
    )
    return


@app.cell
def __(titanic):
    # ========== BÀI 1 ==========
    bai1 = titanic.groupby("Survived")["Age"].mean().round(2)
    print(bai1)
    return (bai1,)


@app.cell
def __(titanic):
    # ========== BÀI 2 ==========
    if {"SibSp", "Parch"}.issubset(titanic.columns):
        df_b2 = titanic.copy()
        df_b2["FamilySize"] = df_b2["SibSp"] + df_b2["Parch"] + 1
        rate = df_b2.groupby("FamilySize")["Survived"].mean().round(3)
        print(rate)
    else:
        print("Cột SibSp/Parch không có (dữ liệu fallback). Bỏ qua bài 2.")
    return


@app.cell
def __(pd, titanic):
    # ========== BÀI 3 ==========
    if "Sex" in titanic.columns and "Pclass" in titanic.columns:
        pivot = pd.pivot_table(
            titanic, index="Pclass", columns="Sex",
            values="Survived", aggfunc="mean"
        ).round(3)
        print(pivot)
    return


@app.cell
def __(pd, titanic):
    # ========== BÀI 4 ==========
    df_ml = titanic.copy()
    drop_cols = [c for c in ["Name", "Ticket", "Cabin", "PassengerId"]
                 if c in df_ml.columns]
    df_ml = df_ml.drop(columns=drop_cols)

    if "Age" in df_ml:
        df_ml["Age"] = df_ml["Age"].fillna(df_ml["Age"].median())
    if "Embarked" in df_ml:
        df_ml["Embarked"] = df_ml["Embarked"].fillna(df_ml["Embarked"].mode()[0])

    cat_cols = [c for c in ["Sex", "Embarked"] if c in df_ml.columns]
    df_ml = pd.get_dummies(df_ml, columns=cat_cols, drop_first=True)

    y = df_ml["Survived"]
    X = df_ml.drop(columns=["Survived"])
    print("X.shape =", X.shape, "| y.shape =", y.shape)
    print("Cột X:", list(X.columns))
    return X, cat_cols, df_ml, drop_cols, y


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - Pandas = Excel + SQL trong Python, mạnh và nhanh.
        - 4 thao tác cốt lõi: **filter / select / aggregate / join**.
        - Luôn `.info()` và `.isna().sum()` ngay sau khi load dữ liệu.
        - Bước tiếp theo: học **trực quan hoá** với Matplotlib & Seaborn.
        """
    )
    return


if __name__ == "__main__":
    app.run()
