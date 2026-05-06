"""Moondream demo on port 3005.

Tests Moondream2 capabilities (detect, point, caption, query) on geological core images.
Goal: evaluate whether Moondream can replace/augment our YOLO+Qwen3-VL pipeline for:
  - crack/vein detection (geotech params M67)
  - mineralization cross-check (M109)
  - independent VLM (M71)
"""
import os
import io
import json
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForCausalLM

# Patch transformers.PreTrainedModel before any model loads remote code that subclasses it
import transformers
_PT = transformers.PreTrainedModel
if not hasattr(_PT, 'all_tied_weights_keys'):
    _PT.all_tied_weights_keys = {}

DEVICE = os.environ.get("MOONDREAM_DEVICE", "cpu")  # CPU by default — all GPUs occupied
MODEL_REVISION = "2025-06-21"

print(f"Loading Moondream2 on {DEVICE}...")
model = AutoModelForCausalLM.from_pretrained(
    "vikhyatk/moondream2",
    revision=MODEL_REVISION,
    trust_remote_code=True,
    torch_dtype=torch.float32 if DEVICE == "cpu" else torch.float16,
).to(DEVICE)
print("Loaded.")

# Pre-load a few sample core images
SAMPLES_DIR = Path("/home/dastrix/workspace/tauken/rlvr/dataset/zhsb")
EXAMPLES = []
for tray_dir in sorted(SAMPLES_DIR.glob("*ZHS_023_25/photo/dry")):
    for img in sorted(tray_dir.glob("*.JPG"))[:3]:
        EXAMPLES.append(str(img))
for tray_dir in sorted(SAMPLES_DIR.glob("*ZHS_001_25/photo/cut")):
    for img in sorted(tray_dir.glob("*.jpg"))[:3]:
        EXAMPLES.append(str(img))


def annotate_boxes(image: Image.Image, objects: list, color="red") -> Image.Image:
    """Draw bounding boxes on image. Coords from Moondream are normalized [0,1]."""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=max(14, W // 60))
    except Exception:
        font = ImageFont.load_default()
    for i, obj in enumerate(objects, 1):
        x_min = obj["x_min"] * W
        y_min = obj["y_min"] * H
        x_max = obj["x_max"] * W
        y_max = obj["y_max"] * H
        draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=4)
        draw.text((x_min + 4, max(0, y_min - 22)), f"#{i}", fill=color, font=font)
    return img


def annotate_points(image: Image.Image, points: list, color="lime") -> Image.Image:
    img = image.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size
    r = max(8, W // 120)
    for i, p in enumerate(points, 1):
        x, y = p["x"] * W, p["y"] * H
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color, outline="black", width=2)
        draw.text((x + r + 4, y - r), str(i), fill=color)
    return img


def run_detect(image, query):
    if image is None or not query:
        return None, "Загрузите фото и введите запрос"
    res = model.detect(image, query.strip())
    objs = res.get("objects", [])
    annotated = annotate_boxes(image, objs)
    info = {
        "query": query,
        "count": len(objs),
        "objects": objs,
    }
    return annotated, json.dumps(info, indent=2, ensure_ascii=False)


def run_point(image, query):
    if image is None or not query:
        return None, "Загрузите фото и введите запрос"
    res = model.point(image, query.strip())
    points = res.get("points", [])
    annotated = annotate_points(image, points)
    info = {
        "query": query,
        "count": len(points),
        "points": points,
    }
    return annotated, json.dumps(info, indent=2, ensure_ascii=False)


def run_caption(image, length):
    if image is None:
        return "Загрузите фото"
    res = model.caption(image, length=length)
    return res.get("caption", "(empty)")


def run_query(image, q, reasoning):
    if image is None or not q:
        return "Загрузите фото и введите вопрос"
    res = model.query(image, q.strip(), reasoning=reasoning)
    out = res.get("answer", "(empty)")
    if reasoning and res.get("reasoning"):
        out = f"{out}\n\n--- reasoning ---\n{res['reasoning']}"
    return out


# Pre-set queries useful for geological cores
DETECT_PRESETS = [
    "crack",
    "fracture",
    "white quartz vein",
    "vein",
    "oxidation patch",
    "dark spot",
    "rock contact",
    "rust stain",
    "mineral inclusion",
    "sulfide mineral",
]

POINT_PRESETS = [
    "crack",
    "vein",
    "oxidation",
    "rock boundary",
    "mineral spot",
]

QUERY_PRESETS = [
    "What rock type is this?",
    "Describe the texture and structure of this core sample.",
    "Are there visible cracks? How many and at what angles?",
    "Are there any mineral veins? Describe their composition and orientation.",
    "Is there visible mineralization (sulfides, oxides)?",
    "Describe the colour and degree of weathering.",
]

with gr.Blocks(title="Moondream — геологический керн", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌙 Moondream Demo — геологический керн\nЛокальная VLM 2B параметров. Тест способностей detect/point/caption/query на наших данных.")

    with gr.Tab("🔍 Detect (bbox)"):
        with gr.Row():
            with gr.Column():
                img_d = gr.Image(type="pil", label="Фото керна")
                q_d = gr.Textbox(label="Что искать (англ.)", placeholder="crack / vein / oxidation patch")
                presets_d = gr.Radio(DETECT_PRESETS, label="Пресеты", value="crack")
                presets_d.change(lambda x: x, inputs=presets_d, outputs=q_d)
                btn_d = gr.Button("🔍 Найти", variant="primary")
            with gr.Column():
                out_img_d = gr.Image(type="pil", label="Аннотировано")
                out_json_d = gr.Code(label="Координаты", language="json")
        btn_d.click(run_detect, inputs=[img_d, q_d], outputs=[out_img_d, out_json_d])
        gr.Examples(EXAMPLES, inputs=img_d, label="Примеры")

    with gr.Tab("📍 Point (точки)"):
        with gr.Row():
            with gr.Column():
                img_p = gr.Image(type="pil", label="Фото керна")
                q_p = gr.Textbox(label="Что точечно отметить", placeholder="crack / vein / oxidation")
                presets_p = gr.Radio(POINT_PRESETS, label="Пресеты", value="crack")
                presets_p.change(lambda x: x, inputs=presets_p, outputs=q_p)
                btn_p = gr.Button("📍 Точки", variant="primary")
            with gr.Column():
                out_img_p = gr.Image(type="pil", label="Аннотировано")
                out_json_p = gr.Code(label="Координаты точек", language="json")
        btn_p.click(run_point, inputs=[img_p, q_p], outputs=[out_img_p, out_json_p])
        gr.Examples(EXAMPLES, inputs=img_p, label="Примеры")

    with gr.Tab("💬 Caption (описание)"):
        with gr.Row():
            with gr.Column():
                img_c = gr.Image(type="pil", label="Фото керна")
                length_c = gr.Radio(["short", "normal", "long"], value="normal", label="Длина")
                btn_c = gr.Button("💬 Описать", variant="primary")
            with gr.Column():
                out_c = gr.Textbox(label="Описание", lines=10)
        btn_c.click(run_caption, inputs=[img_c, length_c], outputs=out_c)
        gr.Examples(EXAMPLES, inputs=img_c, label="Примеры")

    with gr.Tab("❓ Query (VQA)"):
        with gr.Row():
            with gr.Column():
                img_q = gr.Image(type="pil", label="Фото керна")
                q_q = gr.Textbox(label="Вопрос (англ.)", placeholder="What rock type is this?", lines=2)
                presets_q = gr.Radio(QUERY_PRESETS, label="Пресеты")
                presets_q.change(lambda x: x, inputs=presets_q, outputs=q_q)
                reasoning = gr.Checkbox(label="Reasoning mode", value=False)
                btn_q = gr.Button("❓ Спросить", variant="primary")
            with gr.Column():
                out_q = gr.Textbox(label="Ответ", lines=10)
        btn_q.click(run_query, inputs=[img_q, q_q, reasoning], outputs=out_q)
        gr.Examples(EXAMPLES, inputs=img_q, label="Примеры")

    gr.Markdown("---\n**Модель**: vikhyatk/moondream2 @ {} | **Устройство**: {} | **Free / open weights, commercial use OK**".format(MODEL_REVISION, DEVICE))


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=3005, share=False)
