#!/usr/bin/env python3
"""
Тест RISEF/kern_yolo_seg - отдельное приложение
Порт: 7870
"""

import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO

# Загрузка обеих моделей
print("Loading models...")
model_best = YOLO("models/kern_yolo_seg/best.pt")
model_best2 = YOLO("models/kern_yolo_seg/best_2.pt")
print(f"best.pt: task={model_best.task}, classes={model_best.names}")
print(f"best_2.pt: task={model_best2.task}, classes={model_best2.names}")
print("Ready!")


def run_segmentation(image, model_choice, confidence, imgsz):
    if image is None:
        return None, "Загрузите изображение"

    model = model_best if model_choice == "best.pt" else model_best2
    img_np = np.array(image)

    results = model.predict(source=img_np, imgsz=int(imgsz), conf=confidence, verbose=False)
    result = results[0]

    # Статистика
    cores = 0
    cracks = 0
    if result.boxes is not None:
        for cls in result.boxes.cls.cpu().numpy():
            if int(cls) == 0:
                cores += 1
            elif int(cls) == 1:
                cracks += 1

    annotated = result.plot()[:, :, ::-1]

    stats = f"**Кернов:** {cores}\n**Трещин:** {cracks}\n**Всего детекций:** {cores + cracks}"
    return Image.fromarray(annotated), stats


with gr.Blocks(title="RISEF kern_yolo_seg Test") as demo:
    gr.Markdown("# RISEF/kern_yolo_seg - Тест сегментации")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="Фото керна", type="pil")
            model_choice = gr.Radio(["best.pt", "best_2.pt"], value="best.pt", label="Модель")
            confidence = gr.Slider(0.01, 1.0, value=0.25, step=0.01, label="Confidence")
            imgsz = gr.Radio([640, 1024, 1280], value=1024, label="Image Size")
            btn = gr.Button("Сегментировать", variant="primary")

        with gr.Column():
            output_image = gr.Image(label="Результат")
            output_stats = gr.Markdown(label="Статистика")

    btn.click(run_segmentation, [input_image, model_choice, confidence, imgsz], [output_image, output_stats])

demo.launch(server_name="0.0.0.0", server_port=7870)
