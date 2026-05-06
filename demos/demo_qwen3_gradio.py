#!/usr/bin/env python3
"""
Gradio Demo для обученной модели Qwen3-VL-8B литологического описания
"""

import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import gradio as gr
from datetime import datetime

# Путь к обученной модели
MODEL_PATH = "./Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-156"

print("🚀 Загрузка модели Qwen3-VL-8B для литологии...")
print(f"📂 Путь: {MODEL_PATH}")

# Загрузка модели (только на GPU 0 для скорости)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map={"": 0}  # Загружаем только на GPU 0
)
processor = AutoProcessor.from_pretrained(MODEL_PATH)

print("✅ Модель загружена!")


def generate_description(image, well_name, interval_from, interval_to):
    """
    Генерация литологического описания для фотографии керна

    Args:
        image: PIL Image или путь к изображению
        well_name: Название скважины (например, ZHS_001_25)
        interval_from: Начало интервала (м)
        interval_to: Конец интервала (м)

    Returns:
        str: Литологическое описание
    """
    try:
        # Конвертация в PIL Image если нужно
        if isinstance(image, str):
            image = Image.open(image)

        if image is None:
            return "❌ Ошибка: Загрузите изображение керна"

        # Формирование промпта
        prompt_text = f"Опиши литологию керна на данном снимке. Скважина: {well_name}, интервал: {interval_from}-{interval_to}м."

        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text}
            ]
        }]

        # Применение chat template
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Обработка изображения и текста
        inputs = processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt"
        ).to(model.device)

        # Генерация
        print(f"🔮 Генерация описания для {well_name}, {interval_from}-{interval_to}м...")
        start_time = datetime.now()

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                temperature=None,
                top_p=None
            )

        generation_time = (datetime.now() - start_time).total_seconds()

        # Декодирование результата
        result = processor.batch_decode(output, skip_special_tokens=True)[0]

        # Извлечение ответа ассистента
        if "assistant" in result:
            result = result.split("assistant")[-1].strip()

        print(f"✅ Описание готово ({generation_time:.1f}s)")

        # Форматированный вывод
        output_text = f"""# 📊 Литологическое описание керна

**Скважина:** {well_name}
**Интервал:** {interval_from}-{interval_to} м
**Время генерации:** {generation_time:.1f}s

---

## 📝 Описание

{result}

---

*Сгенерировано моделью: Qwen3-VL-8B (checkpoint-156)*
*Дата обучения: 2026-01-18*
*Loss: 0.0272 (98.1% снижение)*
"""

        return output_text

    except Exception as e:
        import traceback
        error_msg = f"❌ Ошибка при генерации:\n\n{str(e)}\n\n{traceback.format_exc()}"
        print(error_msg)
        return error_msg


# Примеры для быстрого тестирования
examples = [
    ["dataset/zhsb/ZHS_001_25/photo/wet/58.5-66.3.JPG", "ZHS_001_25", "58.5", "66.3"],
    ["dataset/zhsb/ZHS_025_25/photo/cut/66.6-73.8.JPG", "ZHS_025_25", "66.6", "73.8"],
    ["dataset/zhsb/ZHS_004_25/photo/wet/233.4-242.9.jpg", "ZHS_004_25", "233.4", "242.9"],
]

# Создание Gradio интерфейса
with gr.Blocks(title="Qwen3-VL Литология Жосабай") as demo:
    gr.Markdown("""
    # 🪨 Литологическое описание керна - Qwen3-VL-8B

    Обученная модель для автоматического описания керна месторождения Жосабай

    **Модель:** Qwen3-VL-8B-Instruct (Fine-tuned)
    **Checkpoint:** checkpoint-156
    **Loss:** 0.0272 (98.1% снижение)
    **Обучающий датасет:** 1664 примера, 28 скважин
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📸 Входные данные")

            image_input = gr.Image(
                type="pil",
                label="Фотография керна",
                height=400
            )

            with gr.Row():
                well_input = gr.Textbox(
                    label="Скважина",
                    placeholder="ZHS_001_25",
                    value="ZHS_001_25"
                )

            with gr.Row():
                interval_from = gr.Textbox(
                    label="Интервал от (м)",
                    placeholder="58.5",
                    value="58.5"
                )
                interval_to = gr.Textbox(
                    label="Интервал до (м)",
                    placeholder="66.3",
                    value="66.3"
                )

            generate_btn = gr.Button("🔮 Сгенерировать описание", variant="primary", size="lg")

        with gr.Column(scale=1):
            gr.Markdown("### 📝 Результат")

            output = gr.Markdown(
                label="Литологическое описание",
                value="*Загрузите фото керна и нажмите кнопку генерации*"
            )

    gr.Markdown("### 💡 Примеры из датасета")
    gr.Examples(
        examples=examples,
        inputs=[image_input, well_input, interval_from, interval_to],
        outputs=output,
        fn=generate_description,
        cache_examples=False
    )

    # Привязка функции к кнопке
    generate_btn.click(
        fn=generate_description,
        inputs=[image_input, well_input, interval_from, interval_to],
        outputs=output
    )

    gr.Markdown("""
    ---

    ### ℹ️ Информация о модели

    - **Базовая модель:** Qwen/Qwen3-VL-8B-Instruct
    - **Fine-tuning:** Supervised learning, 3 эпохи, DeepSpeed ZeRO-3
    - **GPU:** 3x RTX 5090 (32GB)
    - **Время обучения:** 37 минут 45 секунд
    - **Обучаемые компоненты:** Vision-Language Merger + LLM (36 слоев)
    - **Замороженные компоненты:** Vision Encoder

    ### ⚠️ Ограничения

    - Модель обучена только на месторождении Жосабай
    - Может галлюцинировать детали, отсутствующие на фото
    - Не использовать для критических решений без проверки геологом
    """)

# Запуск
if __name__ == "__main__":
    print("\n" + "="*80)
    print("🌐 Запуск Gradio интерфейса...")
    print("="*80)

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
