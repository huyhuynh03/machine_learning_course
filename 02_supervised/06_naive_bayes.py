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
        # 📗 Bài 2.6 — Naive Bayes

        ## 🎯 Mục tiêu
        - Hiểu **định lý Bayes** và giả định "naive" (độc lập điều kiện).
        - Phân biệt 3 biến thể: **Gaussian / Multinomial / Bernoulli** NB.
        - Biết khi nào NB cho kết quả tốt (nhất là **phân loại văn bản**).

        ## 📐 Khi nào dùng?
        - **Phân loại văn bản**: spam filter, sentiment analysis — NB là baseline kinh điển.
        - Dữ liệu **rất nhiều chiều** (text TF-IDF, BoW).
        - Cần mô hình **train cực nhanh**, ít dữ liệu cũng chạy tốt.
        - Khi cần một **ước lượng xác suất ban đầu** đơn giản.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 1️⃣ Định lý Bayes

        $$ P(y \mid \mathbf{x}) = \frac{P(\mathbf{x} \mid y) \, P(y)}{P(\mathbf{x})} $$

        Để phân loại, ta chọn lớp `y` có xác suất hậu nghiệm lớn nhất:
        $$ \hat{y} = \arg\max_y P(y) \prod_{i=1}^{n} P(x_i \mid y) $$

        ### Vì sao "Naive"?
        Giả định **các đặc trưng độc lập với nhau khi biết y** — gần như không đúng trong thực tế,
        nhưng mô hình **vẫn hoạt động tốt** một cách bất ngờ. Lý do: ngay cả khi xác suất ước lượng
        không chính xác, **thứ tự** giữa các lớp vẫn đúng → dự đoán đúng.

        ### Lợi ích của giả định naive
        - Số tham số giảm từ $O(2^n)$ xuống còn $O(n)$.
        - Train cực nhanh: chỉ cần đếm/ước lượng cho mỗi feature riêng lẻ.
        - Robust với dữ liệu nhỏ.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 2️⃣ Ba biến thể của Naive Bayes

        | Biến thể | Giả định phân phối của feature | Khi nào dùng |
        |---|---|---|
        | **GaussianNB** | Liên tục theo phân phối chuẩn | Feature dạng số (như iris) |
        | **MultinomialNB** | Đếm rời rạc (số lần xuất hiện) | Bag-of-Words, TF-IDF |
        | **BernoulliNB** | Nhị phân (có/không) | Đặc trưng có/không, vd: từ có xuất hiện trong văn bản |
        """
    )
    return


@app.cell
def __(mo):
    mo.md("## 3️⃣ Gaussian Naive Bayes — ví dụ với Iris")
    return


@app.cell
def __():
    from sklearn.naive_bayes import GaussianNB
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    return GaussianNB, classification_report, load_iris, train_test_split


@app.cell
def __(GaussianNB, classification_report, load_iris, train_test_split):
    iris = load_iris(as_frame=True)
    Xtr, Xte, ytr, yte = train_test_split(
        iris.data, iris.target, test_size=0.2,
        random_state=42, stratify=iris.target,
    )
    gnb = GaussianNB().fit(Xtr, ytr)
    print(f"Test accuracy: {gnb.score(Xte, yte):.4f}")
    print(classification_report(
        yte, gnb.predict(Xte), target_names=iris.target_names,
    ))
    return Xte, Xtr, gnb, iris, yte, ytr


@app.cell
def __(mo):
    mo.md(
        r"""
        Dù là mô hình "naive" và đơn giản, GaussianNB đạt accuracy ~95% trên iris,
        gần bằng các mô hình phức tạp hơn.
        """
    )
    return


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 4️⃣ Multinomial NB — Phân loại văn bản (Spam filter)

        ### Pipeline điển hình:
        1. **Vectorize** văn bản → ma trận đếm hoặc TF-IDF.
        2. Đưa vào `MultinomialNB`.
        3. Predict.
        """
    )
    return


@app.cell
def __():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    return CountVectorizer, MultinomialNB, Pipeline, TfidfVectorizer


@app.cell
def __(MultinomialNB, Pipeline, TfidfVectorizer):
    # Dataset mini về spam (giả lập đơn giản)
    texts = [
        "free money now click here",
        "win lottery prize click",
        "cheap meds buy online",
        "free coupon limited offer",
        "meeting tomorrow at 10am",
        "lunch with the team today",
        "project report attached",
        "please review the document",
        "viagra discount click link",
        "see you at the conference",
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]  # 1=spam, 0=ham

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("nb",    MultinomialNB(alpha=1.0)),
    ])
    pipe.fit(texts, labels)

    test_texts = [
        "free viagra click now",
        "team meeting at 3pm",
        "cheap pills lottery",
    ]
    preds = pipe.predict(test_texts)
    proba = pipe.predict_proba(test_texts)
    for t, p, pr in zip(test_texts, preds, proba):
        tag = "SPAM" if p == 1 else "HAM "
        print(f"[{tag}] (P spam = {pr[1]:.3f})  {t}")
    return labels, p, pipe, pr, preds, proba, t, tag, test_texts, texts


@app.cell
def __(mo):
    mo.md("## 5️⃣ Ví dụ thực tế hơn — 20 Newsgroups")
    return


@app.cell
def __(MultinomialNB, Pipeline, TfidfVectorizer, classification_report):
    from sklearn.datasets import fetch_20newsgroups

    cats = ["sci.space", "rec.sport.hockey",
            "comp.graphics", "talk.politics.misc"]
    try:
        train_ng = fetch_20newsgroups(subset="train", categories=cats,
                                      remove=("headers", "footers", "quotes"))
        test_ng = fetch_20newsgroups(subset="test", categories=cats,
                                     remove=("headers", "footers", "quotes"))
        loaded = True
    except Exception as e:
        print("Không tải được dataset (mạng):", e)
        loaded = False

    if loaded:
        clf = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", min_df=2)),
            ("nb",    MultinomialNB(alpha=0.1)),
        ])
        clf.fit(train_ng.data, train_ng.target)
        print(f"Test accuracy: {clf.score(test_ng.data, test_ng.target):.4f}")
        print(classification_report(
            test_ng.target, clf.predict(test_ng.data),
            target_names=train_ng.target_names,
        ))
    return cats, clf, fetch_20newsgroups, loaded, test_ng, train_ng


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 6️⃣ Tham số `alpha` — Laplace smoothing

        Vấn đề: nếu một từ chưa xuất hiện trong tập train của lớp `y`, $P(\text{từ}|y) = 0$
        → tích sẽ ra 0 dù các từ khác nói khác. Giải pháp: **Laplace smoothing**:
        $$ P(x_i \mid y) = \frac{\text{count}(x_i, y) + \alpha}{N_y + \alpha \cdot V} $$

        - `alpha = 0`: không làm mượt (rủi ro 0 xác suất).
        - `alpha = 1`: smoothing chuẩn (mặc định).
        - Có thể tinh chỉnh từ 0.01 → 1 qua cross-validation.
        """
    )
    return


@app.cell
def __(MultinomialNB, Pipeline, TfidfVectorizer, loaded, test_ng, train_ng):
    if loaded:
        print("alpha | accuracy")
        for a in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0]:
            p_ = Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", min_df=2)),
                ("nb",    MultinomialNB(alpha=a)),
            ]).fit(train_ng.data, train_ng.target)
            print(f"{a:5.3f} | {p_.score(test_ng.data, test_ng.target):.4f}")
    return a, p_


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 7️⃣ Bernoulli NB — đặc trưng nhị phân

        Khi đặc trưng chỉ là 0/1 (vd: "từ này có xuất hiện trong email không?"),
        BernoulliNB phù hợp hơn MultinomialNB.
        """
    )
    return


@app.cell
def __(CountVectorizer, Pipeline, classification_report, loaded, test_ng, train_ng):
    from sklearn.naive_bayes import BernoulliNB
    if loaded:
        bnb = Pipeline([
            ("vec", CountVectorizer(stop_words="english", binary=True)),
            ("nb",  BernoulliNB(alpha=1.0)),
        ]).fit(train_ng.data, train_ng.target)
        print(f"BernoulliNB acc: {bnb.score(test_ng.data, test_ng.target):.4f}")
    return BernoulliNB, bnb


@app.cell
def __(mo):
    mo.md(
        r"""
        ## 8️⃣ So sánh nhanh: NB vs các mô hình khác

        | Mô hình | Train | Predict | Bộ nhớ | Accuracy text |
        |---|---|---|---|---|
        | NB | ⚡ Rất nhanh | ⚡ Rất nhanh | 💾 Ít | 🎯 Tốt |
        | LogReg | 🐢 Vừa | ⚡ Nhanh | 💾 Ít | 🎯 Tốt hơn |
        | SVM linear | 🐢 Chậm | ⚡ Nhanh | 💾 Vừa | 🎯 Rất tốt |
        | RandomForest | 🐢 Chậm | 🐢 Chậm | 💾 Nhiều | 🎯 Khá |

        ### Điểm mạnh thực sự của NB
        - Khi tập train có **rất ít dữ liệu** (vài chục → vài trăm mẫu).
        - Khi cần **streaming** (huấn luyện online, từng mẫu một).
        - Làm **baseline** trước khi đầu tư mô hình phức tạp.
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
        Trên tập breast cancer, so sánh GaussianNB với LogisticRegression. Mô hình nào tốt hơn?

        ### Bài 2
        Trên 20 newsgroups (4 categories), so sánh:
          - `MultinomialNB(alpha=0.1)`
          - `LogisticRegression(max_iter=1000)`
          - `LinearSVC`
        Mô hình nào cho accuracy cao nhất? Mô hình nào train nhanh nhất?

        ### Bài 3
        Áp dụng `MultinomialNB` lên SMS spam dataset (file CSV public, hoặc dùng dataset spam có sẵn).
        Tính precision/recall trên class spam.

        ### Bài 4 (giải thích mô hình)
        Sau khi train MultinomialNB trên 20 newsgroups, in **top 10 từ** đặc trưng nhất cho mỗi class.
        Gợi ý: dùng `nb.feature_log_prob_` và `vectorizer.get_feature_names_out()`.
        """
    )
    return


@app.cell
def __(GaussianNB, train_test_split):
    # ========== BÀI 1 ==========
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    bc = load_breast_cancer()
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
        bc.data, bc.target, test_size=0.2,
        random_state=42, stratify=bc.target,
    )
    sc = StandardScaler().fit(Xb_tr)

    gnb_b1 = GaussianNB().fit(Xb_tr, yb_tr)
    lr_b1 = LogisticRegression(max_iter=2000).fit(
        sc.transform(Xb_tr), yb_tr
    )
    print(f"GaussianNB         : {gnb_b1.score(Xb_te, yb_te):.4f}")
    print(f"LogisticRegression : {lr_b1.score(sc.transform(Xb_te), yb_te):.4f}")
    return (
        LogisticRegression,
        StandardScaler,
        Xb_te,
        Xb_tr,
        bc,
        gnb_b1,
        load_breast_cancer,
        lr_b1,
        sc,
        yb_te,
        yb_tr,
    )


@app.cell
def __(
    MultinomialNB,
    Pipeline,
    TfidfVectorizer,
    loaded,
    test_ng,
    train_ng,
):
    # ========== BÀI 2 ==========
    if loaded:
        import time
        from sklearn.linear_model import LogisticRegression as LR
        from sklearn.svm import LinearSVC

        models_b2 = {
            "MultinomialNB": MultinomialNB(alpha=0.1),
            "LogReg":        LR(max_iter=2000, n_jobs=-1),
            "LinearSVC":     LinearSVC(),
        }

        for name, m in models_b2.items():
            pipe_ = Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", min_df=2)),
                ("clf",   m),
            ])
            t0 = time.time()
            pipe_.fit(train_ng.data, train_ng.target)
            train_t = time.time() - t0
            acc = pipe_.score(test_ng.data, test_ng.target)
            print(f"{name:14s} | acc={acc:.4f} | train_time={train_t:.2f}s")
    return LR, LinearSVC, acc, m, models_b2, name, pipe_, t0, time, train_t


@app.cell
def __(MultinomialNB, Pipeline, TfidfVectorizer, loaded, train_ng):
    # ========== BÀI 4 (in top 10 từ mỗi class) ==========
    import numpy as np
    if loaded:
        clf2 = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", min_df=2)),
            ("nb",    MultinomialNB(alpha=0.1)),
        ]).fit(train_ng.data, train_ng.target)

        vec = clf2.named_steps["tfidf"]
        nb = clf2.named_steps["nb"]
        feats = np.array(vec.get_feature_names_out())

        for cls_idx, cls_name in enumerate(train_ng.target_names):
            top = nb.feature_log_prob_[cls_idx].argsort()[-10:][::-1]
            print(f"\n📌 {cls_name}: {', '.join(feats[top])}")
    return clf2, cls_idx, cls_name, feats, nb, np, top, vec


@app.cell
def __(mo):
    mo.md(
        r"""
        ---
        ## ✅ Tổng kết
        - Naive Bayes = giả định độc lập + định lý Bayes → đơn giản đến bất ngờ.
        - **Hiệu quả nhất với text** (Multinomial NB + TF-IDF).
        - Train cực nhanh, ít dữ liệu vẫn chạy tốt → luôn nên thử như **baseline**.
        - Hết phần học có giám sát! Bước tiếp theo: **K-Means** (học không giám sát).
        """
    )
    return


if __name__ == "__main__":
    app.run()
