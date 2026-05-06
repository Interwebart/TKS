# Инструкция по запуску обучения на удаленном сервере (172.16.42.82)

## ✅ Что уже скопировано:

1. `/home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune/` - код для обучения
2. `/home/dastrix/workspace/tauken/rlvr/dataset/lithology_qwen_format.json` - датасет
3. `/home/dastrix/workspace/tauken/rlvr/start_qwen_training.sh` - скрипт запуска

## 📦 Что нужно установить на удаленном сервере:

### 1. Создать виртуальное окружение

```bash
cd /home/dastrix/workspace/tauken/rlvr/Qwen3-VL
python3 -m venv venv_qwen_ft
source venv_qwen_ft/bin/activate
```

### 2. Установить зависимости

**Вариант А: Через UV (рекомендуется)**
```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --python venv_qwen_ft/bin/python
uv pip install transformers accelerate deepspeed pillow tqdm --python venv_qwen_ft/bin/python
uv pip install flash-attn --python venv_qwen_ft/bin/python
```

**Вариант Б: Через pip**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate deepspeed pillow tqdm
pip install flash-attn --no-build-isolation
```

### 3. Проверить Flash Attention

```bash
python -c "from flash_attn import flash_attn_func; print('✅ Flash Attention работает')"
```

### 4. Проверить конфигурацию

```bash
cd /home/dastrix/workspace/tauken/rlvr
cat start_qwen_training.sh
```

Убедитесь что:
- `CUDA_VISIBLE_DEVICES` указывает на правильные GPU
- Пути к датасету корректны

### 5. Запустить обучение

```bash
cd /home/dastrix/workspace/tauken/rlvr
chmod +x start_qwen_training.sh
./start_qwen_training.sh
```

Или в фоновом режиме с логированием:
```bash
nohup ./start_qwen_training.sh > training.log 2>&1 &
tail -f training.log
```

## 🔧 Настройка GPU

Проверьте доступные GPU:
```bash
nvidia-smi
```

Если нужно использовать другие GPU, измените в `Qwen3-VL/qwen-vl-finetune/scripts/sft_lithology_8b.sh`:
```bash
export CUDA_VISIBLE_DEVICES=0,1,2  # Укажите нужные GPU
NPROC_PER_NODE=3  # Количество GPU
```

## 📊 Мониторинг обучения

```bash
# Просмотр логов
tail -f training.log

# Проверка использования GPU
watch -n 1 nvidia-smi

# Tensorboard (если установлен)
tensorboard --logdir=Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3
```

## 🚨 Известные проблемы

1. **Flash Attention не работает** - используйте `eager` attention:
   - В `Qwen3-VL/qwen-vl-finetune/qwenvl/train/train_qwen.py` строка 206:
   - Измените на `train(attn_implementation="eager")`

2. **Out of Memory** - уменьшите batch size:
   - В `scripts/sft_lithology_8b.sh` измените `batch_size=1` или `grad_accum_steps=16`

3. **DeepSpeed не найден** - установите:
   ```bash
   uv pip install deepspeed --python venv_qwen_ft/bin/python
   ```

## 📁 Структура после установки

```
/home/dastrix/workspace/tauken/rlvr/
├── Qwen3-VL/
│   ├── venv_qwen_ft/           # Виртуальное окружение
│   └── qwen-vl-finetune/
│       ├── qwenvl/             # Код обучения
│       ├── scripts/            # Скрипты запуска
│       └── output_lithology_qwen3/  # Checkpoint'ы (создастся при обучении)
├── dataset/
│   ├── lithology_qwen_format.json  # Датасет
│   └── zhsb/                   # Фотографии
└── start_qwen_training.sh      # Скрипт запуска
```

## ⏱️ Ожидаемое время обучения

- 3 эпохи на 1664 примерах: ~1.5 часа
- Checkpoint каждые 200 шагов
- Всего 210 шагов (при batch_size=1, grad_accum=8)
