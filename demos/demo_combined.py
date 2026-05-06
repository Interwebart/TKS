#!/usr/bin/env python3
"""
Комбинированное демо: Классификация породы + Сегментация трещин + VLM описание
Порт: 7890
"""

import torch
import numpy as np
import gradio as gr
from PIL import Image
from pathlib import Path
from ultralytics import YOLO
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# ============== Пути к моделям ==============
CLASSIFIER_PATH = "/home/dastrix/workspace/tauken/rlvr/runs/classify/rock_35_class/weights/best.pt"
SEGMENTATION_PATH = "/home/dastrix/workspace/tauken/rlvr/models/kern_yolo_seg/best_2.pt"
VLM_PATH = "./Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-156"

# ============== Загрузка моделей ==============
print("🔄 Загрузка моделей...")

# 1. Классификатор пород (35 классов)
print("📦 Загрузка классификатора пород...")
classifier = YOLO(CLASSIFIER_PATH)
print(f"   ✅ Классов: {len(classifier.names)}")

# 2. Сегментация трещин
print("📦 Загрузка детектора трещин...")
segmentor = YOLO(SEGMENTATION_PATH)
print(f"   ✅ Классов: {segmentor.names}")

# 3. VLM для литологии
print("📦 Загрузка Qwen3-VL...")
vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(
    VLM_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map={"": 0}
)
vlm_processor = AutoProcessor.from_pretrained(VLM_PATH)
print("   ✅ VLM загружена")

print("✅ Все модели загружены!")

# ============== Словарь пород ==============
ROCK_NAMES_RU = {
    "albitite": "Альбитит", "altered_breccia": "Измененная брекчия",
    "amphibolite": "Амфиболит", "andesite": "Андезит", "basalt": "Базальт",
    "biotite_gneiss": "Биотитовый гнейс", "calciphyre": "Кальцифир",
    "carbonatite": "Карбонатит", "dacite": "Дацит", "diorite": "Диорит",
    "dolerite": "Долерит", "dunite": "Дунит", "gabbro": "Габбро",
    "gabbro-diorite": "Габбро-диорит", "gabbro-norite": "Габбро-норит",
    "granite": "Гранит", "granodiorite": "Гранодиорит",
    "granosyenite": "Граносиенит", "harzburgite": "Гарцбургит",
    "hornblendite": "Горнблендит", "lherzolite": "Лерцолит",
    "melanocratic_gabbro": "Меланократовое габбро", "monzonite": "Монцонит",
    "peridotite": "Перидотит", "plagiogranite": "Плагиогранит",
    "pyroxenite": "Пироксенит", "quartz_diorite": "Кварцевый диорит",
    "quartz_monzodiorite": "Кварцевый монцодиорит",
    "quartz_monzonite": "Кварцевый монцонит",
    "quartz_syenite": "Кварцевый сиенит", "serpentinite": "Серпентинит",
    "syenite": "Сиенит", "tonalite": "Тоналит", "websterite": "Вебстерит",
    "wehrlite": "Верлит",
}


def translate_rock(name):
    key = name.lower().replace(" ", "_").replace("-", "_")
    return ROCK_NAMES_RU.get(key, name)


# ============== Функции анализа ==============

def classify_rock(image):
    """Классификация типа породы"""
    if image is None:
        return "Нет изображения", ""

    img = image.resize((512, 512))
    results = classifier.predict(source=np.array(img), verbose=False)
    result = results[0]

    if result.probs is None:
        return "Ошибка классификации", ""

    # Top-1
    top1_idx = result.probs.top1
    top1_conf = float(result.probs.top1conf) * 100
    top1_name = classifier.names[top1_idx]
    top1_ru = translate_rock(top1_name)

    # Top-5
    top5_indices = result.probs.top5
    top5_confs = result.probs.top5conf.tolist()

    top5_text = "| # | Порода | EN | % |\n|---|--------|-----|---|\n"
    for i, (idx, conf) in enumerate(zip(top5_indices, top5_confs)):
        name_en = classifier.names[idx]
        name_ru = translate_rock(name_en)
        top5_text += f"| {i+1} | {name_ru} | {name_en} | {conf*100:.1f}% |\n"

    main = f"## 🪨 {top1_ru}\n**({top1_name})**\n\n**Уверенность:** {top1_conf:.1f}%"
    return main, top5_text


def segment_cracks(image):
    """Сегментация трещин"""
    if image is None:
        return None, "Нет изображения"

    img_np = np.array(image)
    results = segmentor.predict(source=img_np, verbose=False)
    result = results[0]

    # Подсчет трещин
    crack_count = 0
    crack_area_pct = 0.0

    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for i, cls in enumerate(classes):
            if int(cls) == 1:  # crack class
                crack_count += 1
                mask_area = masks[i].sum()
                total_area = masks[i].size
                crack_area_pct += (mask_area / total_area) * 100

        # Визуализация
        annotated = result.plot()
        annotated_img = Image.fromarray(annotated)
    else:
        annotated_img = image

    stats = f"""## 🔍 Результат сегментации

**Обнаружено трещин:** {crack_count}
**Площадь трещин:** {crack_area_pct:.2f}% от изображения

### Классы модели:
- `core` (0) - керн
- `crack` (1) - трещина
"""

    return annotated_img, stats


def vlm_describe(image):
    """VLM описание литологии"""
    if image is None:
        return "Загрузите изображение"

    SYSTEM_PROMPT = """Проанализируй фотографию керна и составь литологическое описание.

Требования:
- НЕ указывай глубину, интервалы и метраж
- Опиши только: литологию, тип породы, структуру, текстуру, цвет, трещиноватость, минерализацию, вторичные изменения
- Описание должно быть сплошным текстом без привязки к конкретным глубинам"""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Опиши литологию керна. ЗАПРЕЩЕНО писать интервалы, глубины, метры."}
            ]
        }
    ]

    text = vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = vlm_processor(text=[text], images=[image], padding=True, return_tensors="pt").to(vlm_model.device)

    with torch.no_grad():
        output = vlm_model.generate(**inputs, max_new_tokens=512, do_sample=False)

    result = vlm_processor.batch_decode(output, skip_special_tokens=True)[0]

    # Извлекаем ответ
    if "assistant" in result:
        result = result.split("assistant")[-1].strip()

    return result


def full_analysis(image):
    """Полный анализ: классификация + сегментация + VLM"""
    if image is None:
        return None, "Загрузите изображение", "", ""

    # 1. Классификация
    rock_main, rock_top5 = classify_rock(image)

    # 2. Сегментация трещин
    seg_img, seg_stats = segment_cracks(image)

    # 3. VLM описание
    vlm_text = vlm_describe(image)

    # Комбинированный результат
    combined = f"""# 📊 Полный анализ керна

---
{rock_main}

---
{seg_stats}

---
## 📝 Литологическое описание (VLM)

{vlm_text}
"""

    return seg_img, combined, rock_top5, vlm_text


# ============== Gradio UI ==============
with gr.Blocks(title="Kern Analysis Combined", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
# 🪨 Комбинированный анализ керна

**Модели:**
- 🏷️ Классификатор пород (35 классов)
- 🔍 Сегментация трещин (YOLO)
- 📝 VLM литология (Qwen3-VL)
""")

    with gr.Tabs():
        # Tab 1: Полный анализ
        with gr.TabItem("📊 Полный анализ"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_full = gr.Image(label="Фото керна", type="pil")
                    btn_full = gr.Button("🚀 Анализировать", variant="primary", size="lg")

                with gr.Column(scale=1):
                    output_seg = gr.Image(label="Сегментация")
                    output_combined = gr.Markdown(label="Результат")

            with gr.Row():
                output_top5 = gr.Markdown(label="Top-5 пород")

            btn_full.click(
                full_analysis,
                inputs=[input_full],
                outputs=[output_seg, output_combined, output_top5]
            )

        # Tab 2: Только классификация
        with gr.TabItem("🏷️ Классификация"):
            with gr.Row():
                with gr.Column():
                    input_cls = gr.Image(label="Изображение", type="pil")
                    btn_cls = gr.Button("Классифицировать", variant="primary")
                with gr.Column():
                    out_cls_main = gr.Markdown()
                    out_cls_top5 = gr.Markdown()

            btn_cls.click(classify_rock, [input_cls], [out_cls_main, out_cls_top5])

        # Tab 3: Только сегментация
        with gr.TabItem("🔍 Сегментация трещин"):
            with gr.Row():
                with gr.Column():
                    input_seg = gr.Image(label="Изображение", type="pil")
                    btn_seg = gr.Button("Сегментировать", variant="primary")
                with gr.Column():
                    out_seg_img = gr.Image(label="Результат")
                    out_seg_stats = gr.Markdown()

            btn_seg.click(segment_cracks, [input_seg], [out_seg_img, out_seg_stats])

        # Tab 4: Только VLM
        with gr.TabItem("📝 VLM Описание"):
            with gr.Row():
                with gr.Column():
                    input_vlm = gr.Image(label="Изображение", type="pil")
                    btn_vlm = gr.Button("Описать", variant="primary")
                with gr.Column():
                    out_vlm = gr.Textbox(label="Литологическое описание", lines=20)

            btn_vlm.click(vlm_describe, [input_vlm], [out_vlm])


if __name__ == "__main__":
    print("\n🚀 Комбинированный анализ керна - http://localhost:7890\n")
    demo.launch(server_name="0.0.0.0", server_port=7890, show_error=True)
