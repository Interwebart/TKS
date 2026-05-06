#!/usr/bin/env python3
"""
Простой Gradio Demo для Qwen3-VL-8B литологии
"""

import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import gradio as gr

MODEL_PATH = "./Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-156"

print("🚀 Загрузка модели...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map={"": 0}
)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
print("✅ Модель загружена!")


def generate(image, well, interval_from, interval_to):
    if image is None:
        return "❌ Загрузите изображение"

    try:
        prompt = f"Опиши литологию керна на данном снимке. Скважина: {well}, интервал: {interval_from}-{interval_to}м."

        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
            ]
        }]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

        result = processor.batch_decode(output, skip_special_tokens=True)[0]
        if "assistant" in result:
            result = result.split("assistant")[-1].strip()

        return f"**{well}, {interval_from}-{interval_to}м:**\n\n{result}"
    except Exception as e:
        return f"❌ Ошибка: {e}"


demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Image(type="pil", label="Фото керна"),
        gr.Textbox(label="Скважина", value="ZHS_001_25"),
        gr.Textbox(label="Интервал от", value="58.5"),
        gr.Textbox(label="Интервал до", value="66.3"),
    ],
    outputs=gr.Markdown(label="Описание"),
    title="Qwen3-VL Литология",
    description="Обученная модель для описания керна месторождения Жосабай"
)

if __name__ == "__main__":
    print("🌐 Запуск Gradio...")
    demo.launch(server_name="0.0.0.0", server_port=7860)
