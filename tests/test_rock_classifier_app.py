#!/usr/bin/env python3
"""
Тестовое Gradio приложение для классификатора пород (35 классов)
Порт: 7882
"""

import gradio as gr
from ultralytics import YOLO
from PIL import Image
import numpy as np
from pathlib import Path

# Путь к модели
MODEL_PATH = Path("/home/dastrix/workspace/tauken/rlvr/runs/classify/rock_35_class/weights/best.pt")

print(f"Loading model from: {MODEL_PATH}")
model = YOLO(str(MODEL_PATH))
print(f"Model loaded! Classes: {len(model.names)}")

# Словарь перевода пород
ROCK_NAMES_RU = {
    "albitite": "Альбитит",
    "altered_breccia": "Измененная брекчия",
    "amphibolite": "Амфиболит",
    "andesite": "Андезит",
    "basalt": "Базальт",
    "biotite_gneiss": "Биотитовый гнейс",
    "calciphyre": "Кальцифир",
    "carbonatite": "Карбонатит",
    "dacite": "Дацит",
    "diorite": "Диорит",
    "dolerite": "Долерит",
    "dunite": "Дунит",
    "gabbro": "Габбро",
    "gabbro-diorite": "Габбро-диорит",
    "gabbro-norite": "Габбро-норит",
    "granite": "Гранит",
    "granodiorite": "Гранодиорит",
    "granosyenite": "Граносиенит",
    "harzburgite": "Гарцбургит",
    "hornblendite": "Горнблендит",
    "lherzolite": "Лерцолит",
    "melanocratic_gabbro": "Меланократовое габбро",
    "monzonite": "Монцонит",
    "peridotite": "Перидотит",
    "plagiogranite": "Плагиогранит",
    "pyroxenite": "Пироксенит",
    "quartz_diorite": "Кварцевый диорит",
    "quartz_monzodiorite": "Кварцевый монцодиорит",
    "quartz_monzonite": "Кварцевый монцонит",
    "quartz_syenite": "Кварцевый сиенит",
    "serpentinite": "Серпентинит",
    "syenite": "Сиенит",
    "tonalite": "Тоналит",
    "websterite": "Вебстерит",
    "wehrlite": "Верлит",
}


def translate_rock(name):
    """Перевод названия породы."""
    key = name.lower().replace(" ", "_").replace("-", "_")
    return ROCK_NAMES_RU.get(key, name)


def classify_rock(image):
    """Классификация породы."""
    if image is None:
        return "Загрузите изображение", ""

    # Convert to PIL if numpy
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert("RGB")

    # Resize to 512x512
    image = image.resize((512, 512))

    # Predict
    results = model.predict(source=np.array(image), verbose=False)
    result = results[0]

    if result.probs is None:
        return "Не удалось классифицировать", ""

    # Top-1
    top1_idx = result.probs.top1
    top1_conf = float(result.probs.top1conf) * 100
    top1_name = model.names[top1_idx]
    top1_ru = translate_rock(top1_name)

    # Top-5
    top5_indices = result.probs.top5
    top5_confs = result.probs.top5conf.tolist()

    top5_text = "### Top-5 предсказания:\n\n"
    top5_text += "| # | Порода | EN | Вероятность |\n"
    top5_text += "|---|--------|-----|-------------|\n"

    for i, (idx, conf) in enumerate(zip(top5_indices, top5_confs)):
        name_en = model.names[idx]
        name_ru = translate_rock(name_en)
        conf_pct = conf * 100
        marker = "**" if i == 0 else ""
        top5_text += f"| {i+1} | {marker}{name_ru}{marker} | {name_en} | {conf_pct:.1f}% |\n"

    main_result = f"## {top1_ru}\n### ({top1_name})\n### Уверенность: {top1_conf:.1f}%"

    return main_result, top5_text


# Gradio UI
with gr.Blocks(title="Rock Classifier Test") as demo:
    gr.Markdown("# 🪨 Тест классификатора пород (35 классов)")
    gr.Markdown(f"**Модель:** `{MODEL_PATH}`")

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="Изображение породы", type="pil")
            btn_classify = gr.Button("Классифицировать", variant="primary")

        with gr.Column(scale=1):
            output_main = gr.Markdown(label="Результат")
            output_top5 = gr.Markdown(label="Top-5")

    # Примеры из датасета
    gr.Markdown("### Примеры из тестового датасета:")

    # Get some example images
    test_dir = Path("/home/dastrix/workspace/tauken/rlvr/dataset/DCID/DCID-512-35/test")
    examples = []
    if test_dir.exists():
        for class_dir in sorted(test_dir.iterdir())[:10]:  # First 10 classes
            images = list(class_dir.glob("*.jpg"))[:1]  # 1 image per class
            for img in images:
                examples.append([str(img)])

    if examples:
        gr.Examples(examples=examples, inputs=input_image)

    btn_classify.click(classify_rock, [input_image], [output_main, output_top5])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7882)
