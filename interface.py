from pathlib import Path
from typing import Dict, Tuple, List

import gradio as gr
import numpy as np
import torch
from PIL import Image

import pathlib
from torch.serialization import add_safe_globals
add_safe_globals([pathlib.PosixPath])

from breed_classifier.data.datamodule import AlbumentationsTransform, BreedDataModule
from breed_classifier.data.transforms import build_transforms
from breed_classifier.models.efficientnet import EfficientNetClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Налаштування для різних моделей
MODEL_CONFIGS: Dict[str, Dict[str, Path]] = {
    "Kaggle Dog Breed": {
        "ckpt": Path("outputs_kaggle/best.ckpt"),
        "class_map": Path("outputs_kaggle/class_map.tsv"),
    },
    "Oxford-IIIT Pet": {
        "ckpt": Path("outputs_oxford/best.ckpt"),
        "class_map": Path("outputs_oxford/class_map.tsv"),
    },
    "Stanford Dogs": {
        "ckpt": Path("outputs_stanford/best.ckpt"),
        "class_map": Path("outputs_stanford/class_map.tsv"),
    },
}

# Кеш для завантажених моделей, щоб не вантажити кожного разу
_loaded_models: Dict[str, Tuple[EfficientNetClassifier, Dict[int, str]]] = {}

# Трансформа для валідації / інференсу (та ж сама, що й у train/predict)
_, eval_tf, _ = build_transforms(image_size=300)
_eval_transform = AlbumentationsTransform(eval_tf)


def load_model(model_name: str) -> Tuple[EfficientNetClassifier, Dict[int, str]]:
    """Завантажити модель і мапу класів (з кешем)."""
    if model_name in _loaded_models:
        return _loaded_models[model_name]

    cfg = MODEL_CONFIGS[model_name]
    ckpt_path = cfg["ckpt"]
    class_map_path = cfg["class_map"]

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not class_map_path.exists():
        raise FileNotFoundError(f"Class map not found: {class_map_path}")

    model: EfficientNetClassifier = EfficientNetClassifier.load_from_checkpoint(ckpt_path)
    model.eval()
    model.to(DEVICE)

    class_map = BreedDataModule.load_class_map(class_map_path)

    _loaded_models[model_name] = (model, class_map)
    return model, class_map


def predict(image: Image.Image, model_name: str, top_k: int = 5) -> List[List[str]]:
    """Основна функція для Gradio: приймає зображення, повертає top-k порід."""
    if image is None:
        return [["No image", "0.0"]]

    model, class_map = load_model(model_name)

    # Перетворюємо PIL.Image -> numpy -> тензор з трансформацією
    img_np = np.array(image.convert("RGB"))
    tensor = _eval_transform(img_np).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        k = min(top_k, probs.shape[1])
        topk = torch.topk(probs, k=k)

    indices = topk.indices.squeeze(0).tolist()
    scores = topk.values.squeeze(0).tolist()

    rows: List[List[str]] = []
    for idx, score in zip(indices, scores):
        label = class_map.get(idx, str(idx))
        rows.append([label, f"{score * 100:.2f}%"])
    return rows


def main():
    with gr.Blocks(title="Animal Breed Classifier") as demo:
        gr.Markdown("# 🐾 Система визначення породи тварин")
        gr.Markdown(
            "Завантажте фото собаки або кота, "
            "оберіть навчений датасет — і модель поверне найбільш ймовірні породи."
        )

        with gr.Row():
            with gr.Column():
                model_choice = gr.Dropdown(
                    choices=list(MODEL_CONFIGS.keys()),
                    value="Kaggle Dog Breed",
                    label="Обрати модель",
                )
                image_input = gr.Image(type="pil", label="Зображення тварини")
                submit_btn = gr.Button("Класифікувати")
            with gr.Column():
                output_table = gr.Dataframe(
                    headers=["Порода", "Ймовірність"],
                    label="Результати класифікації (Top-k)",
                    row_count=5,
                    col_count=2,
                )

        submit_btn.click(
            fn=predict,
            inputs=[image_input, model_choice],
            outputs=output_table,
        )

    demo.launch(share=True, debug=True)


if __name__ == "__main__":
    main()
