from pathlib import Path
import shutil
from typing import List

from sklearn.model_selection import train_test_split

ROOT = Path("data_raw/stanford-dogs/images")

OUT_ROOT = Path("data_stanford")
TRAIN_OUT = OUT_ROOT / "train"
VAL_OUT = OUT_ROOT / "val"
TRAIN_RATIO = 0.8  # 80% train / 20% val
RANDOM_STATE = 42


def split_files(files: List[Path]):
    if len(files) == 0:
        return [], []
    train_files, val_files = train_test_split(
        files,
        train_size=TRAIN_RATIO,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    return train_files, val_files


def copy_files(files: List[Path], root: Path, class_name: str):
    dst_dir = root / class_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        dst = dst_dir / src.name
        shutil.copy2(src, dst)


def main():
    if not ROOT.exists():
        raise FileNotFoundError(f"{ROOT} does not exist")

    class_dirs = [d for d in ROOT.iterdir() if d.is_dir()]
    print(f"Found {len(class_dirs)} class folders")

    for class_dir in class_dirs:
        class_name = class_dir.name  # наприклад "n02085620-Chihuahua"
        files = sorted(class_dir.glob("*.jpg"))
        if not files:
            print("No files in", class_dir)
            continue

        train_files, val_files = split_files(files)

        copy_files(train_files, TRAIN_OUT, class_name)
        copy_files(val_files, VAL_OUT, class_name)

    print("Done! Stanford Dogs dataset prepared in", OUT_ROOT)


if __name__ == "__main__":
    main()
