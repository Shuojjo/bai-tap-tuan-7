"""
Demo phân loại hoa Iris bằng scikit-learn: So sánh k-NN và MLP
Tác giả: Phạm Vũ Hải - MSV: 26022825 - Lớp: AI4
Bài tập Tuần 7 (Hoạt động Slide 83 - Buổi 8: AI hoạt động như thế nào?)
"""

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    # 1. Tải bộ dữ liệu Iris (150 mẫu, 4 đặc trưng, 3 loài hoa)
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = iris.target_names

    # 2. Chia tập huấn luyện / kiểm tra theo tỉ lệ 70/30, giữ nguyên tỉ lệ lớp
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # 3. Chuẩn hóa đặc trưng (chỉ fit trên tập huấn luyện để tránh rò rỉ dữ liệu)
    scaler = StandardScaler().fit(X_tr)
    X_tr_sc = scaler.transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    # 4. Đánh giá trên tập kiểm tra 70/30
    configs = [
        ("k-NN (k=5, dữ liệu gốc)", KNeighborsClassifier(n_neighbors=5), X_tr, X_te),
        ("k-NN (k=5, đã chuẩn hóa)", KNeighborsClassifier(n_neighbors=5), X_tr_sc, X_te_sc),
        (
            "MLP (16, 8) (đã chuẩn hóa)",
            MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
            X_tr_sc,
            X_te_sc,
        ),
    ]

    print("=== KẾT QUẢ TRÊN TẬP KIỂM TRA (70/30, random_state=42) ===")
    for name, model, tr_x, te_x in configs:
        model.fit(tr_x, y_tr)
        train_acc = accuracy_score(y_tr, model.predict(tr_x))
        pred = model.predict(te_x)
        test_acc = accuracy_score(y_te, pred)
        print(f"\n--- {name} ---")
        print(f"Train accuracy: {train_acc:.3f} | Test accuracy: {test_acc:.3f}")
        print("Ma trận nhầm lẫn:")
        print(confusion_matrix(y_te, pred))
        print("Báo cáo phân loại:")
        print(classification_report(y_te, pred, target_names=target_names))

    # 5. Đánh giá ổn định hơn bằng kiểm tra chéo 5 phần (5-fold CV)
    # Dùng Pipeline để chuẩn hóa độc lập trong từng fold, tránh rò rỉ dữ liệu
    print("=== KIỂM TRA CHÉO 5 PHẦN (5-FOLD CROSS-VALIDATION) ===")
    cv_models = [
        ("k-NN (k=5)", KNeighborsClassifier(n_neighbors=5)),
        ("MLP (16, 8)", MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)),
    ]
    for name, model in cv_models:
        pipe = make_pipeline(StandardScaler(), model)
        scores = cross_val_score(pipe, X, y, cv=5)
        print(f"{name:12s}: mean = {scores.mean():.3f} | std = {scores.std():.3f}")


if __name__ == "__main__":
    main()
