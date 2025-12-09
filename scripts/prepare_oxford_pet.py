from pathlib import Path
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split

# ШЛЯХИ ПІД СЕБЕ (але краще так, щоб усе було в проекті)
IMAGES_DIR = Path("data_raw/oxford-pet/images")

OUT_ROOT = Path("data_oxford")
TRAIN_OUT = OUT_ROOT / "train"
VAL_OUT = OUT_ROOT / "val"
VAL_SIZE = 0.2  # 20% на валідацію
RANDOM_STATE = 42


def collect_files():
    files = sorted(IMAGES_DIR.glob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"No .jpg files found in {IMAGES_DIR}")
    data = []
    for f in files:
        # Abyssinian_1.jpg -> "Abyssinian"
        breed = f.stem.split("_")[0]
        data.append({"path": f, "breed": breed})
    return pd.DataFrame(data)


def copy_split(df: pd.DataFrame, root: Path):
    for _, row in df.iterrows():
        src: Path = row["path"]
        breed: str = row["breed"]
        dst_dir = root / breed
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        shutil.copy2(src, dst)


def main():
    df = collect_files()
    print(f"Total images: {len(df)}; unique breeds: {df['breed'].nunique()}")

    train_df, val_df = train_test_split(
        df,
        test_size=VAL_SIZE,
        stratify=df["breed"],
        random_state=RANDOM_STATE,
    )

    print("Copying TRAIN split...")
    copy_split(train_df, TRAIN_OUT)
    print("Copying VAL split...")
    copy_split(val_df, VAL_OUT)

    print("Done! Oxford dataset prepared in", OUT_ROOT)


if __name__ == "__main__":
    main()
