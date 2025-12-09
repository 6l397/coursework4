from pathlib import Path
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# ШЛЯХИ ПІД СЕБЕ
ROOT = Path("data_raw/dog-breed-identification")
TRAIN_IMAGES = ROOT / "train"
LABELS_CSV = ROOT / "labels.csv"

OUT_ROOT = Path("data")       # тут буде готовий ImageFolder
TRAIN_OUT = OUT_ROOT / "train"
VAL_OUT = OUT_ROOT / "val"
VAL_SIZE = 0.2  # 20% на валідацію

def main():
    df = pd.read_csv(LABELS_CSV)  # columns: id, breed

    train_ids, val_ids = train_test_split(
        df, test_size=VAL_SIZE, stratify=df["breed"], random_state=42
    )

    def copy_split(split_df, split_root):
        for _, row in split_df.iterrows():
            img_id = row["id"]
            breed = row["breed"]
            src = TRAIN_IMAGES / f"{img_id}.jpg"
            dst_dir = split_root / breed
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"{img_id}.jpg"
            if not src.exists():
                print("WARNING: not found", src)
                continue
            shutil.copy2(src, dst)

    print("Copying TRAIN...")
    copy_split(train_ids, TRAIN_OUT)
    print("Copying VAL...")
    copy_split(val_ids, VAL_OUT)
    print("Done! Data folder structure created in", OUT_ROOT)

if __name__ == "__main__":
    main()
