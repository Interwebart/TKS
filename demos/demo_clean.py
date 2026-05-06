#!/usr/bin/env python3
"""
Простой Gradio Demo - только фото → описание
"""

import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import gradio as gr

MODEL_PATH = "./Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-156"

SYSTEM_PROMPT = """Проанализируй фотографию керна и составь литологическое описание.

Требования:
- НЕ указывай глубину, интервалы и метраж
- Опиши только: литологию, тип породы, структуру, текстуру, цвет, трещиноватость, минерализацию, вторичные изменения
- Описание должно быть сплошным текстом без привязки к конкретным глубинам"""

print("🚀 Загрузка модели Qwen3-VL-8B...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map={"": 0}
)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
print("✅ Модель загружена на GPU 0")


def generate(image):
    """Генерация описания керна только по фото"""
    if image is None:
        return "❌ Загрузите изображение керна"

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Опиши литологию керна. ЗАПРЕЩЕНО писать интервалы, глубины, метры. Только сплошной текст описания породы."}
                ]
            }
        ]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

        print("🔮 Генерация описания...")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

        result = processor.batch_decode(output, skip_special_tokens=True)[0]

        # Извлечение ответа ассистента
        if "assistant" in result:
            result = result.split("assistant")[-1].strip()

        print("✅ Описание готово")
        return result

    except Exception as e:
        import traceback
        error = f"❌ Ошибка:\n{str(e)}\n\n{traceback.format_exc()}"
        print(error)
        return error


# Простой интерфейс - только фото
demo = gr.Interface(
    fn=generate,
    inputs=gr.Image(type="pil", label="📸 Фотография керна"),
    outputs=gr.Textbox(label="📝 Литологическое описание", lines=20),
    title="🪨 Литология Жосабай - Модель A",
    description="Загрузите фото керна и получите литологическое описание."
)

if __name__ == "__main__":
    print("🚀 Модель A - http://localhost:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
