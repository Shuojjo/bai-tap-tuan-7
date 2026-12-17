"""
Tệp gen_data.py (bản tái tạo / mô phỏng)
Sinh lại 3 tệp CSV trong thư mục data/:
  - data/iris.csv        : Bộ dữ liệu Iris gốc từ scikit-learn (150 mẫu)
  - data/diem_thi.csv    : Dữ liệu điểm thi mô phỏng bám sát Slide 16 & kết quả slide (60 mẫu)
  - data/khach_hang.csv  : Dữ liệu khách hàng mô phỏng bám sát Slide 16 & cụm Slide 35 (150 mẫu)

Chạy từ thư mục gốc:
    python gen_data.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris


def gen_iris(out_dir: Path) -> None:
    iris = load_iris()
    df = pd.DataFrame(
        iris.data, columns=["dai_dai", "rong_dai", "dai_canh", "rong_canh"]
    )
    df["nhan"] = iris.target
    df.to_csv(out_dir / "iris.csv", index=False)


def gen_diem_thi(out_dir: Path, seed: int = 490) -> None:
    # 6 dòng mẫu hiển thị ở Slide 16
    first_6 = [
        (5.8, 2, 6.7, 1),
        (8.1, 3, 7.8, 1),
        (7.1, 2, 7.8, 1),
        (2.4, 3, 2.8, 0),
        (3.1, 3, 4.3, 0),
        (7.9, 4, 7.3, 1),
    ]
    rng = np.random.default_rng(seed)
    gio_hoc = np.round(rng.uniform(0.5, 9.0, 54), 1)
    so_buoi_vang = rng.integers(0, 6, 54)
    diem = np.clip(
        np.round(1.6 + 0.88 * gio_hoc - 0.27 * so_buoi_vang + rng.normal(0, 0.70, 54), 1),
        0.0,
        10.0,
    )
    dau = (diem >= 5.0).astype(int)
    rows = first_6 + list(zip(gio_hoc, so_buoi_vang, diem, dau))
    df = pd.DataFrame(rows, columns=["gio_hoc", "so_buoi_vang", "diem", "dau"])
    df.to_csv(out_dir / "diem_thi.csv", index=False)


def gen_khach_hang(out_dir: Path, seed: int = 75) -> None:
    # 6 dòng mẫu hiển thị ở Slide 16
    first_6 = [
        (68.9, 58),
        (32.4, 66),
        (58.6, 42),
        (103.5, 26),
        (54.3, 42),
        (56.5, 44),
    ]
    rng = np.random.default_rng(seed)
    c0 = np.column_stack([rng.normal(29.0, 5.0, 49), rng.normal(73.5, 8.0, 49)])
    c1 = np.column_stack([rng.normal(60.3, 6.0, 56), rng.normal(49.0, 9.0, 56)])
    c2 = np.column_stack([rng.normal(88.3, 6.0, 39), rng.normal(24.9, 8.5, 39)])
    rest = np.vstack([c0, c1, c2])
    rng.shuffle(rest)

    data = np.vstack([np.array(first_6, dtype=float), rest])
    thu_nhap = np.clip(np.round(data[:, 0], 1), 15.0, 110.0)
    diem_chi_tieu = np.clip(np.round(data[:, 1], 0), 5, 98).astype(int)
    df = pd.DataFrame({"thu_nhap": thu_nhap, "diem_chi_tieu": diem_chi_tieu})
    df.to_csv(out_dir / "khach_hang.csv", index=False)


if __name__ == "__main__":
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    gen_iris(data_dir)
    gen_diem_thi(data_dir)
    gen_khach_hang(data_dir)
    print("Da tao xong 3 tep CSV trong thu muc data/!")
