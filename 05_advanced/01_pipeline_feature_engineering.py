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
        # 📔 Bài 5.1 — Pipeline & Feature Engineering

        ## 🎯 Mục tiêu
        - Hiểu vì sao **Pipeline** là bắt buộc trong ML production.
        - Nắm các kỹ thuật Feature Engineering phổ biến.
        - Xử lý dữ liệu hỗn hợp (số + phân loại) bằng `ColumnTransformer`.
        - Xây dựng pipeline end-to-end từ raw data → prediction.

        ## 🤔 Vì sao Pipeline?
        - Tránh **data leakage** (đã học ở bài trước).
        - Code **gọn, tái sử dụng**, dễ deploy.
        - Dễ kết hợp với `GridSearchCV` / `cross_val_score`.
        - Đảm bảo **reproducibility** — cùng pipeline cho train & inference.
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 1️⃣ Pipeline cơ bản")
    return


@app.cell
def __():
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.datasets import load_breast_cancer
    return (
        LogisticRegression,
        MinMaxScaler,
        PCA,
        Pipeline,
        StandardScaler,
        cross_val_score,
        load_breast_cancer,
        make_pipeline,
        train_test_split,
    )


@app.cell
def __(
    LogisticRegression,
    Pipeline,
    StandardScaler,
    cross_val_score,
    load_breast_cancer,
):
    data = load_breast_cancer()
    X, y = data.data, data.target

    # Pipeline rõ ràng
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=2000)),
    ])

    scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    print(f"Pipeline CV: {scores.mean():.4f} ± {scores.std():.4f}")
    return X, data, pipe, scores, y


@app.cell
def __(
    LogisticRegression,
    StandardScaler,
    cross_val_score,
    make_pipeline,
    X,
    y,
):
    # make_pipeline — tự đặt tên
    pipe2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    scores2 = cross_val_score(pipe2, X, y, cv=5)
    print(f"make_pipeline: {scores2.mean():.4f}")
    print("Steps:", [name for name, _ in pipe2.steps])
    return pipe2, scores2


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Feature Engineering — Kỹ thuật tạo đặc trưng

        Feature Engineering = **nghệ thuật** biến dữ liệu thô thành đặc trưng mà mô hình hiểu được.
        Đây là nơi **kiến thức nghiệp vụ** phát huy tác dụng.

        ### Các kỹ thuật phổ biến:

        | Kỹ thuật | Ý nghĩa | Ví dụ |
        |---|---|---|
        | **Scaling** | Đưa feature về cùng scale | StandardScaler, MinMaxScaler |
        | **Log transform** | Giảm skewness | `np.log1p(income)` |
        | **Binning** | Rời rạc hoá biến liên tục | Tuổi → nhóm tuổi |
        | **Polynomial** | Tạo feature bậc cao | `x², x₁·x₂` |
        | **One-hot** | Mã hoá biến phân loại | `pd.get_dummies` |
        | **Ordinal** | Mã hoá có thứ tự | Thấp=0, TB=1, Cao=2 |
        | **Target encoding** | Mã hoá bằng mean target | Cẩn thận leakage! |
        | **Interaction** | Tổ hợp 2 feature | `area = width * height` |
        | **Date features** | Trích từ datetime | Ngày trong tuần, tháng, quý |
        | **Text features** | TF-IDF, BoW, embeddings | NLP |
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 3️⃣ ColumnTransformer — xử lý dữ liệu hỗn hợp")
    return


@app.cell
def __(np, pd):
    # Tạo dataset giả lập có cả số lẫn phân loại
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame({
        "age":       rng.integers(18, 70, n),
        "income":    rng.exponential(50000, n),
        "education": rng.choice(["HS", "Bachelor", "Master", "PhD"], n),
        "city":      rng.choice(["HN", "HCM", "DN", "HP"], n),
        "purchased": (rng.random(n) > 0.6).astype(int),
    })
    print(df.head())
    print(df.dtypes)
    return df, n, rng


@app.cell
def __():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import (
        StandardScaler as SS,
        OneHotEncoder,
        OrdinalEncoder,
        FunctionTransformer,
    )
    from sklearn.impute import SimpleImputer
    return ColumnTransformer, FunctionTransformer, OneHotEncoder, OrdinalEncoder, SS, SimpleImputer


@app.cell
def __(
    ColumnTransformer,
    FunctionTransformer,
    LogisticRegression,
    OneHotEncoder,
    OrdinalEncoder,
    Pipeline,
    SS,
    cross_val_score,
    df,
    np,
):
    X_df = df.drop(columns="purchased")
    y_df = df["purchased"]

    # Xác định cột
    num_cols = ["age", "income"]
    ord_cols = ["education"]
    cat_cols = ["city"]

    # Transformer cho từng nhóm cột
    num_transformer = Pipeline([
        ("log_income", FunctionTransformer(np.log1p, validate=True)),
        ("scaler",     SS()),
    ])

    ord_transformer = OrdinalEncoder(
        categories=[["HS", "Bachelor", "Master", "PhD"]]
    )

    cat_transformer = OneHotEncoder(drop="first", sparse_output=False)

    # Ghép lại
    preprocessor = ColumnTransformer([
        ("num", num_transformer, num_cols),
        ("ord", ord_transformer, ord_cols),
        ("cat", cat_transformer, cat_cols),
    ])

    # Pipeline hoàn chỉnh
    full_pipe = Pipeline([
        ("prep", preprocessor),
        ("clf",  LogisticRegression(max_iter=1000)),
    ])

    scores_full = cross_val_score(full_pipe, X_df, y_df, cv=5, scoring="accuracy")
    print(f"Full pipeline CV: {scores_full.mean():.4f} ± {scores_full.std():.4f}")
    return (
        X_df,
        cat_cols,
        cat_transformer,
        full_pipe,
        num_cols,
        num_transformer,
        ord_cols,
        ord_transformer,
        preprocessor,
        scores_full,
        y_df,
    )


@app.cell
def __(full_pipe, X_df, y_df):
    # Xem output sau preprocessing
    full_pipe.fit(X_df, y_df)
    prep = full_pipe.named_steps["prep"]
    X_transformed = prep.transform(X_df)
    print("Shape sau transform:", X_transformed.shape)
    print("Feature names:", prep.get_feature_names_out())
    return X_transformed, prep


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Xử lý giá trị thiếu trong Pipeline
        """
    )
    return


@app.cell
def __(
    ColumnTransformer,
    LogisticRegression,
    OneHotEncoder,
    Pipeline,
    SS,
    SimpleImputer,
    cross_val_score,
    np,
    pd,
):
    # Dataset có NaN
    rng2 = np.random.default_rng(0)
    n2 = 300
    df_nan = pd.DataFrame({
        "feat1": rng2.normal(0, 1, n2),
        "feat2": rng2.normal(5, 2, n2),
        "cat1":  rng2.choice(["A", "B", "C", None], n2),
    })
    df_nan.loc[rng2.choice(n2, 30, replace=False), "feat1"] = np.nan
    df_nan.loc[rng2.choice(n2, 20, replace=False), "feat2"] = np.nan
    y_nan = (rng2.random(n2) > 0.5).astype(int)

    print("NaN counts:")
    print(df_nan.isna().sum())

    # Pipeline xử lý NaN
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  SS()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("ohe",     OneHotEncoder(drop="first", sparse_output=False,
                                  handle_unknown="ignore")),
    ])

    prep_nan = ColumnTransformer([
        ("num", num_pipe, ["feat1", "feat2"]),
        ("cat", cat_pipe, ["cat1"]),
    ])

    pipe_nan = Pipeline([
        ("prep", prep_nan),
        ("clf",  LogisticRegression()),
    ])

    sc_nan = cross_val_score(pipe_nan, df_nan, y_nan, cv=5)
    print(f"\nPipeline with NaN handling: {sc_nan.mean():.4f}")
    return cat_pipe, df_nan, n2, num_pipe, pipe_nan, prep_nan, rng2, sc_nan, y_nan


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 5️⃣ Polynomial Features — tạo feature bậc cao
        """
    )
    return


@app.cell
def __(Pipeline, SS, cross_val_score, np, plt):
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    rng3 = np.random.default_rng(0)
    x = np.linspace(-3, 3, 200).reshape(-1, 1)
    y_poly = 0.5 * x.ravel() ** 3 - 2 * x.ravel() + rng3.normal(0, 2, 200)

    fig_p, ax_p = plt.subplots(figsize=(7, 4))
    ax_p.scatter(x, y_poly, alpha=0.4, s=15)

    for deg in [1, 3, 7]:
        pipe_p = Pipeline([
            ("poly", PolynomialFeatures(degree=deg, include_bias=False)),
            ("sc",   SS()),
            ("lr",   LinearRegression()),
        ])
        pipe_p.fit(x, y_poly)
        y_hat = pipe_p.predict(x)
        r2 = r2_score(y_poly, y_hat)
        ax_p.plot(x, y_hat, label=f"deg={deg}, R²={r2:.3f}", linewidth=2)

    ax_p.legend()
    ax_p.set_title("Polynomial Features")
    fig_p
    return LinearRegression, PolynomialFeatures, ax_p, deg, fig_p, pipe_p, r2, r2_score, rng3, x, y_hat, y_poly


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Feature Selection trong Pipeline

        Chọn feature quan trọng nhất, bỏ feature nhiễu:
        - `SelectKBest`: chọn K feature có score cao nhất (chi2, f_classif).
        - `SelectFromModel`: dùng feature importance từ mô hình (RF, Lasso).
        """
    )
    return


@app.cell
def __(LogisticRegression, Pipeline, SS, X, cross_val_score, y):
    from sklearn.feature_selection import SelectKBest, f_classif

    pipe_fs = Pipeline([
        ("scaler",  SS()),
        ("select",  SelectKBest(f_classif, k=10)),
        ("clf",     LogisticRegression(max_iter=2000)),
    ])
    sc_fs = cross_val_score(pipe_fs, X, y, cv=5)
    print(f"30 features: {cross_val_score(Pipeline([('sc', SS()), ('clf', LogisticRegression(max_iter=2000))]), X, y, cv=5).mean():.4f}")
    print(f"10 features: {sc_fs.mean():.4f}")
    return SelectKBest, f_classif, pipe_fs, sc_fs


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Custom Transformer — tự viết bước biến đổi

        Khi cần logic riêng (vd: tạo feature `BMI = weight / height²`),
        dùng `FunctionTransformer` hoặc kế thừa `BaseEstimator + TransformerMixin`.
        """
    )
    return


@app.cell
def __(np, pd):
    from sklearn.base import BaseEstimator, TransformerMixin

    class AgeGroupTransformer(BaseEstimator, TransformerMixin):
        """Biến tuổi thành nhóm tuổi."""
        def __init__(self, bins=None):
            self.bins = bins or [0, 18, 30, 50, 100]

        def fit(self, X, y=None):
            return self

        def transform(self, X):
            X_ = pd.DataFrame(X).copy()
            X_["age_group"] = pd.cut(
                X_.iloc[:, 0], bins=self.bins, labels=False
            )
            return X_.values

    # Test
    ages = np.array([[15], [25], [45], [70]])
    agt = AgeGroupTransformer()
    print(agt.fit_transform(ages))
    return AgeGroupTransformer, BaseEstimator, TransformerMixin, ages, agt


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 8️⃣ Bài toán thực tế — Titanic end-to-end Pipeline
        """
    )
    return


@app.cell
def __(np, pd, train_test_split):
    URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    try:
        titanic = pd.read_csv(URL)
    except Exception:
        rng_t = np.random.default_rng(0)
        n_t = 891
        titanic = pd.DataFrame({
            "Survived": rng_t.integers(0, 2, n_t),
            "Pclass":   rng_t.integers(1, 4, n_t),
            "Sex":      rng_t.choice(["male", "female"], n_t),
            "Age":      rng_t.normal(30, 12, n_t).clip(1, 80),
            "SibSp":    rng_t.integers(0, 5, n_t),
            "Parch":    rng_t.integers(0, 4, n_t),
            "Fare":     rng_t.exponential(30, n_t),
            "Embarked": rng_t.choice(["S", "C", "Q", None], n_t),
        })

    # Feature engineering
    titanic["FamilySize"] = titanic["SibSp"] + titanic["Parch"] + 1
    titanic["IsAlone"] = (titanic["FamilySize"] == 1).astype(int)

    features = ["Pclass", "Sex", "Age", "Fare", "Embarked",
                "FamilySize", "IsAlone"]
    X_t = titanic[features]
    y_t = titanic["Survived"]

    Xt_tr, Xt_te, yt_tr, yt_te = train_test_split(
        X_t, y_t, test_size=0.2, random_state=42, stratify=y_t,
    )
    print("Train:", Xt_tr.shape, "| Test:", Xt_te.shape)
    return URL, X_t, Xt_te, Xt_tr, features, titanic, y_t, yt_te, yt_tr


@app.cell
def __(
    ColumnTransformer,
    OneHotEncoder,
    Pipeline,
    SimpleImputer,
    SS,
    Xt_te,
    Xt_tr,
    yt_te,
    yt_tr,
):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report

    num_features = ["Age", "Fare", "FamilySize", "IsAlone", "Pclass"]
    cat_features = ["Sex", "Embarked"]

    preprocessor_t = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  SS()),
        ]), num_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe",     OneHotEncoder(drop="first", sparse_output=False,
                                      handle_unknown="ignore")),
        ]), cat_features),
    ])

    pipe_titanic = Pipeline([
        ("prep", preprocessor_t),
        ("clf",  RandomForestClassifier(n_estimators=200, random_state=42)),
    ])

    pipe_titanic.fit(Xt_tr, yt_tr)
    print(f"Test accuracy: {pipe_titanic.score(Xt_te, yt_te):.4f}")
    print(classification_report(yt_te, pipe_titanic.predict(Xt_te)))
    return (
        RandomForestClassifier,
        cat_features,
        classification_report,
        num_features,
        pipe_titanic,
        preprocessor_t,
    )


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 9️⃣ Lưu & tải Pipeline

        ```python
        import joblib

        # Lưu
        joblib.dump(pipe_titanic, "titanic_pipeline.pkl")

        # Tải
        loaded_pipe = joblib.load("titanic_pipeline.pkl")
        loaded_pipe.predict(new_data)
        ```

        Pipeline đã bao gồm **tất cả** bước tiền xử lý → deploy chỉ cần 1 file `.pkl`.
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
        Xây pipeline cho California Housing:
          - Imputer → Log transform cho `MedInc` → StandardScaler → Ridge.
          - Dùng `cross_val_score` đánh giá R².

        ### Bài 2
        Trên Titanic pipeline ở trên, dùng `GridSearchCV` tune:
          - `clf__n_estimators`: [100, 200, 300]
          - `clf__max_depth`: [None, 5, 10]
        In best params.

        ### Bài 3
        Viết custom transformer `LogTransformer` (kế thừa BaseEstimator + TransformerMixin)
        áp dụng `np.log1p` cho các cột chỉ định. Nhúng vào pipeline.

        ### Bài 4
        So sánh pipeline có `PolynomialFeatures(degree=2)` vs không có trên breast cancer.
        Mô hình nào tốt hơn? Có overfit không?
        """
    )
    return


@app.cell
def __(Pipeline, SS, cross_val_score, np):
    # ========== BÀI 1 ==========
    from sklearn.datasets import fetch_california_housing
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import FunctionTransformer as FT

    cal = fetch_california_housing(as_frame=True)
    pipe_b1 = Pipeline([
        ("log_income", FT(np.log1p)),
        ("scaler",     SS()),
        ("ridge",      Ridge(alpha=1.0)),
    ])
    sc_b1 = cross_val_score(pipe_b1, cal.data, cal.target, cv=5, scoring="r2")
    print(f"R² CV: {sc_b1.mean():.4f} ± {sc_b1.std():.4f}")
    return FT, Ridge, cal, fetch_california_housing, pipe_b1, sc_b1


@app.cell
def __(Xt_tr, pipe_titanic, yt_tr):
    # ========== BÀI 2 ==========
    from sklearn.model_selection import GridSearchCV
    grid_t = GridSearchCV(
        pipe_titanic,
        {"clf__n_estimators": [100, 200, 300],
         "clf__max_depth": [None, 5, 10]},
        cv=5, scoring="accuracy", n_jobs=-1,
    ).fit(Xt_tr, yt_tr)
    print(f"Best: {grid_t.best_params_}")
    print(f"Best CV: {grid_t.best_score_:.4f}")
    return GridSearchCV, grid_t


@app.cell
def __(BaseEstimator, Pipeline, SS, TransformerMixin, cross_val_score, np):
    # ========== BÀI 3 ==========
    from sklearn.datasets import load_breast_cancer as lbc
    from sklearn.linear_model import LogisticRegression as LR

    class LogTransformer(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None):
            return self
        def transform(self, X):
            return np.log1p(np.abs(X))

    bc = lbc()
    pipe_b3 = Pipeline([
        ("log", LogTransformer()),
        ("sc",  SS()),
        ("clf", LR(max_iter=2000)),
    ])
    sc_b3 = cross_val_score(pipe_b3, bc.data, bc.target, cv=5)
    print(f"With LogTransformer: {sc_b3.mean():.4f}")
    return LR, LogTransformer, bc, lbc, pipe_b3, sc_b3


@app.cell
def __(Pipeline, PolynomialFeatures, SS, X, cross_val_score, y):
    # ========== BÀI 4 ==========
    from sklearn.linear_model import LogisticRegression as LR2

    pipe_no_poly = Pipeline([("sc", SS()), ("clf", LR2(max_iter=2000))])
    pipe_poly = Pipeline([
        ("sc", SS()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("clf", LR2(max_iter=5000)),
    ])

    sc_no = cross_val_score(pipe_no_poly, X, y, cv=5)
    sc_po = cross_val_score(pipe_poly, X, y, cv=5)
    print(f"Không poly: {sc_no.mean():.4f} ± {sc_no.std():.4f}")
    print(f"Có poly(2): {sc_po.mean():.4f} ± {sc_po.std():.4f}")
    return LR2, pipe_no_poly, pipe_poly, sc_no, sc_po


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - **Pipeline** = chuỗi các bước biến đổi + mô hình, đảm bảo không leakage.
        - **ColumnTransformer** = xử lý cột số và cột phân loại khác nhau.
        - Feature Engineering là **nghệ thuật** — kiến thức nghiệp vụ quan trọng hơn thuật toán.
        - Luôn **lưu pipeline** (joblib) thay vì chỉ lưu model.
        - Bước tiếp theo: **Ensemble & XGBoost** — boosting nâng cao.
        """
    )
    return


if __name__ == "__main__":
    app.run()
