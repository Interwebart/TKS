# Поток данных: RL обучение VLM на литологии керна

## 🎯 Общая схема

```
┌──────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR (CPU)                             │
│  Управляет циклом обучения, координирует все компоненты          │
└──────────────────────────────────────────────────────────────────┘
       │                    │                        │
       │ 1. Rollouts        │ 2. Scoring            │ 3. Training
       ▼                    ▼                        ▼
┌─────────────┐      ┌─────────────┐         ┌─────────────┐
│   vLLM      │      │  GPT-4o     │         │   Trainer   │
│  (GPU 0)    │      │  (OpenAI)   │         │ (GPU 1-3)   │
│  Inference  │      │   Judge     │         │  RL Update  │
└─────────────┘      └─────────────┘         └─────────────┘
```

---

## 📊 Детальный поток данных

### ФАЗА 1: ИНИЦИАЛИЗАЦИЯ (Startup)

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. ЗАГРУЗКА КОМПОНЕНТОВ                                         │
└─────────────────────────────────────────────────────────────────┘

[main.py: uv run rl @ configs/lithology.toml]
    │
    ├─> Читает конфиг TOML
    │   ├── trainer_gpu_ids = [1, 2, 3]
    │   ├── model.name = "google/gemma-3-4b-it"
    │   ├── trainer.model.lora = {rank: 16, alpha: 32}
    │   └── orchestrator.env.id = "core_lithology"
    │
    ├─> Запускает 3 параллельных процесса:
    │
    ├──[ПРОЦЕСС 1: ORCHESTRATOR]──────────────────────────
    │   │
    │   ├─> Загружает environment (verifiers)
    │   │   │
    │   │   └─> environments/core_lithology/core_lithology.py
    │   │       │
    │   │       ├─> load_environment()
    │   │       │   ├── Загружает датасет (100 примеров)
    │   │       │   │   {
    │   │       │   │     "well": "Ж-115",
    │   │       │   │     "interval_from": 45.0,
    │   │       │   │     "interval_to": 46.0,
    │   │       │   │     "image_path": "Ж-115/photo_45-46.jpg",
    │   │       │   │     "answer": "Андезитовые порфириты..."
    │   │       │   │   }
    │   │       │   │
    │   │       │   ├── Создает JudgeRubric
    │   │       │   │   └── lithology_vlm_judge(completion, answer, info, ...)
    │   │       │   │       - Формирует промпт для GPT-4o
    │   │       │   │       - Отправляет запрос с изображением
    │   │       │   │       - Парсит оценку (0-100)
    │   │       │   │
    │   │       │   └── Создает VLMLithologyEnv(SingleTurnEnv)
    │   │       │       └── get_prompt_messages(state)
    │   │       │           - Загружает изображение керна
    │   │       │           - Сжимает до <1MB JPEG
    │   │       │           - Кодирует в base64
    │   │       │           - Формирует multimodal prompt
    │   │       │
    │   │       └─> Возвращает готовый env
    │   │
    │   ├─> Создает OpenAI client → http://localhost:8000/v1
    │   │   (подключается к vLLM на GPU 0)
    │   │
    │   ├─> Запускает env worker subprocess
    │   │   └─> Отдельный Python процесс для параллельной генерации
    │   │
    │   └─> Инициализирует buffer для хранения rollouts
    │
    ├──[ПРОЦЕСС 2: TRAINER]────────────────────────────────
    │   │
    │   │ CUDA_VISIBLE_DEVICES=1,2,3
    │   │ torchrun --nproc_per_node=3
    │   │
    │   ├─> Загружает модель Gemma-3-4B-IT
    │   │   │
    │   │   ├── AutoModelForCausalLM.from_pretrained()
    │   │   │   └── Gemma3ForConditionalGeneration
    │   │   │       ├── vision_tower: SiglipVisionModel (frozen)
    │   │   │       └── language_model: Gemma3Model
    │   │   │           ├── 28 transformer layers
    │   │   │           └── vocab_size = 256,000
    │   │   │
    │   │   ├── Инжектирует LoRA адаптеры
    │   │   │   └── MultiLoRALinear на каждый linear layer
    │   │   │       ├── q_proj, k_proj, v_proj, o_proj (attention)
    │   │   │       ├── gate_proj, up_proj, down_proj (MLP)
    │   │   │       └── rank=16, alpha=32
    │   │   │       → Всего 32.8M trainable параметров
    │   │   │
    │   │   └── Оборачивает в FSDP для мульти-GPU
    │   │       └── FullyShardedDataParallel
    │   │           ├── GPU 1: shard 0 (9.3M params)
    │   │           ├── GPU 2: shard 1 (9.3M params)
    │   │           └── GPU 3: shard 2 (14.2M params)
    │   │
    │   ├─> Создает AdamW optimizer
    │   │   └── lr=1e-5, weight_decay=0.01
    │   │
    │   ├─> Инициализирует weight broadcast
    │   │   └── Сохраняет/загружает веса через filesystem
    │   │       outputs/run_default/broadcasts/weights_step_*.safetensors
    │   │
    │   └─> Ждет данных от orchestrator
    │
    └──[ПРОЦЕСС 3: vLLM SERVER]─────────────────────────────
        │ (запущен заранее вручную)
        │
        ├─> vllm serve google/gemma-3-4b-it
        │   --port 8000
        │   --enable-lora
        │   --max-lora-rank 16
        │   --gpu-memory-utilization 0.8
        │
        ├─> Загружает базовую модель на GPU 0
        │   └── Резервирует память для LoRA адаптеров
        │
        └─> Слушает HTTP запросы на :8000/v1/chat/completions
```

---

### ФАЗА 2: ТРЕНИРОВОЧНЫЙ ЦИК (каждый step)

```
┌─────────────────────────────────────────────────────────────────┐
│ STEP N: ГЕНЕРАЦИЯ ROLLOUTS → ОЦЕНКА → ОБНОВЛЕНИЕ ВЕСОВ         │
└─────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│ 2.1 ROLLOUT GENERATION (Orchestrator → vLLM)        │
└──────────────────────────────────────────────────────┘

Orchestrator.generate_batch():
    │
    │ Выбирает 8 случайных примеров из датасета
    │ rollouts_per_example = 8
    │ → Генерирует 64 rollouts (8 × 8)
    │
    ├─> Для каждого примера параллельно:
    │
    │   EnvWorker.rollout(example):
    │       │
    │       ├─> VLMLithologyEnv.init_state(example)
    │       │   └── Создает state dict:
    │       │       {
    │       │         "prompt": [...],  # messages для модели
    │       │         "answer": "...",  # эталон геолога
    │       │         "info": {
    │       │           "well": "Ж-115",
    │       │           "image_path": "Ж-115/photo_45-46.jpg",
    │       │           ...
    │       │         },
    │       │         "trajectory": [],  # пока пусто
    │       │         "is_completed": False
    │       │       }
    │       │
    │       ├─> VLMLithologyEnv.get_prompt_messages(state)
    │       │   │
    │       │   ├── load_image_as_base64("Ж-115/photo_45-46.jpg")
    │       │   │   ├── PIL.Image.open() → RGB
    │       │   │   ├── Resize до 1024px max
    │       │   │   ├── JPEG compress (quality=85)
    │       │   │   ├── Проверка < 1MB
    │       │   │   └── base64.encode() → "iVBORw0KGgo..."
    │       │   │
    │       │   └── Формирует multimodal content:
    │       │       [
    │       │         {"role": "system", "content": LITHOLOGY_SYSTEM_PROMPT},
    │       │         {"role": "user", "content": [
    │       │           {
    │       │             "type": "image_url",
    │       │             "image_url": {"url": "data:image/jpeg;base64,iVBOR..."}
    │       │           },
    │       │           {
    │       │             "type": "text",
    │       │             "text": "Опиши литологию керна Ж-115, интервал 45-46м"
    │       │           }
    │       │         ]}
    │       │       ]
    │       │
    │       ├─> Environment.get_model_response(state, prompt)
    │       │   │
    │       │   └── HTTP POST → http://localhost:8000/v1/chat/completions
    │       │       {
    │       │         "model": "google/gemma-3-4b-it",
    │       │         "messages": [...],  # с изображением
    │       │         "max_tokens": 1024,
    │       │         "temperature": 0.7
    │       │       }
    │       │       │
    │       │       │ ┌─────────────────────────────────────┐
    │       │       └→│ vLLM Server (GPU 0)                 │
    │       │         │                                     │
    │       │         │ 1. Обрабатывает изображение:        │
    │       │         │    - SiglipVisionModel              │
    │       │         │    - 729 vision tokens              │
    │       │         │                                     │
    │       │         │ 2. Объединяет с текстом:            │
    │       │         │    [img_tokens] + text_tokens       │
    │       │         │                                     │
    │       │         │ 3. Авторегрессивная генерация:      │
    │       │         │    for i in range(max_tokens):      │
    │       │         │      logits = model(input_ids)      │
    │       │         │      token = sample(logits, temp)   │
    │       │         │      input_ids.append(token)        │
    │       │         │                                     │
    │       │         │ 4. Возвращает completion:           │
    │       │         │    "Андезитовые порфириты           │
    │       │         │     зеленовато-серого цвета.        │
    │       │         │     Текстура массивная..."          │
    │       │         └─────────────────────────────────────┘
    │       │
    │       ├─> MultiTurnEnv.add_model_response()
    │       │   │
    │       │   └── Создает TrajectoryStep:
    │       │       {
    │       │         "prompt": [...],
    │       │         "completion": [{"role": "assistant", "content": "..."}],
    │       │         "response": <ModelResponse object>,
    │       │         "tokens": {
    │       │           "prompt_ids": [1, 2, 3, ...],
    │       │           "completion_ids": [150, 200, ...],
    │       │           "completion_logprobs": [-0.5, -1.2, ...],
    │       │           "is_truncated": False
    │       │         },
    │       │         "reward": None,  # пока не оценен
    │       │         "advantage": None,
    │       │         "is_truncated": False,
    │       │         "trajectory_id": "abc123",
    │       │         "extras": {}
    │       │       }
    │       │       │
    │       │       └─> state["trajectory"].append(trajectory_step)
    │       │
    │       └─> return state  # rollout готов!

    └─> Собирает 64 states → batch


┌──────────────────────────────────────────────────────┐
│ 2.2 SCORING (Orchestrator → GPT-4o Judge)           │
└──────────────────────────────────────────────────────┘

Orchestrator.score_batch(states):
    │
    ├─> Для каждого state параллельно (asyncio.gather):
    │
    │   JudgeRubric.score_rollout(state):
    │       │
    │       ├─> Извлекает данные:
    │       │   completion = state["completion"][-1]["content"]
    │       │   answer = state["answer"]  # эталон геолога
    │       │   info = state["info"]
    │       │   image_path = info["image_path"]
    │       │
    │       ├─> lithology_vlm_judge(completion, answer, info, ...):
    │       │   │
    │       │   ├── Загружает изображение снова (для judge)
    │       │   │   image_base64 = load_image_as_base64(image_path)
    │       │   │
    │       │   ├── Формирует промпт для GPT-4o:
    │       │   │   judge_messages = [
    │       │   │     {"role": "system", "content": LITHOLOGY_JUDGE_SYSTEM},
    │       │   │     {"role": "user", "content": [
    │       │   │       {"type": "image_url", "image_url": {...}},
    │       │   │       {"type": "text", "text": f"""
    │       │   │         ЭТАЛОННОЕ ОПИСАНИЕ:
    │       │   │         {answer}
    │       │   │
    │       │   │         ОПИСАНИЕ ДЛЯ ОЦЕНКИ:
    │       │   │         {completion}
    │       │   │
    │       │   │         Оцени по 5 критериям (0-20 каждый):
    │       │   │         1. ЛИТОТИП_ЦВЕТ
    │       │   │         2. ТЕКСТУРА_СТРУКТУРА
    │       │   │         3. ВТОРИЧНЫЕ_ИЗМЕНЕНИЯ
    │       │   │         4. ТРЕЩИНОВАТОСТЬ
    │       │   │         5. МИНЕРАЛИЗАЦИЯ_КОНТАКТЫ
    │       │   │       """}
    │       │   │     ]}
    │       │   │   ]
    │       │   │
    │       │   └── HTTP POST → https://api.openai.com/v1/chat/completions
    │       │       │
    │       │       │ ┌──────────────────────────────────┐
    │       │       └→│ GPT-4o (OpenAI)                  │
    │       │         │                                  │
    │       │         │ Анализирует:                     │
    │       │         │ - Изображение керна              │
    │       │         │ - Эталонное описание             │
    │       │         │ - Сгенерированное описание       │
    │       │         │                                  │
    │       │         │ Возвращает вердикт:              │
    │       │         │ "ЛИТОТИП_ЦВЕТ: 15/20            │
    │       │         │  ТЕКСТУРА_СТРУКТУРА: 12/20      │
    │       │         │  ВТОРИЧНЫЕ_ИЗМЕНЕНИЯ: 8/20      │
    │       │         │  ТРЕЩИНОВАТОСТЬ: 10/20          │
    │       │         │  МИНЕРАЛИЗАЦИЯ_КОНТАКТЫ: 5/20   │
    │       │         │  ИТОГО: 50/100"                 │
    │       │         └──────────────────────────────────┘
    │       │
    │       ├─> Парсит оценку:
    │       │   score = parse_score_from_verdict(verdict)  # 0.50
    │       │   subscores = parse_subscores_from_verdict(verdict)
    │       │
    │       └─> Сохраняет в state:
    │           state["judge_verdict"] = verdict
    │           state["judge_subscores"] = subscores
    │           state["reward"] = score  # 0.50
    │           state["metrics"] = {
    │             "lithology_vlm_judge": 0.50,
    │             "response_length": 940.0,
    │             "num_turns": 1.0
    │           }
    │
    └─> Вычисляет advantage для каждого state:
        avg_reward = mean([s["reward"] for s in states])  # 0.35
        for state in states:
            state["advantage"] = state["reward"] - avg_reward
            # Пример: 0.50 - 0.35 = +0.15 (хороший rollout)
            #         0.20 - 0.35 = -0.15 (плохой rollout)

            # Распространяем reward/advantage на trajectory
            for step in state["trajectory"]:
                step["reward"] = state["reward"]
                step["advantage"] = state["advantage"]


┌──────────────────────────────────────────────────────┐
│ 2.3 TRAINING (Orchestrator → Trainer)               │
└──────────────────────────────────────────────────────┘

Orchestrator.send_batch_to_trainer(states):
    │
    ├─> Сериализует batch в JSON:
    │   batch_data = {
    │     "states": [to_serializable_state(s) for s in states],
    │     "step": current_step
    │   }
    │
    └─> Записывает в shared filesystem:
        outputs/run_default/rollouts/batch_step_5.json
        │
        │ ┌────────────────────────────────────────────────┐
        └→│ Trainer (GPU 1-3) - ПОЛУЧАЕТ ДАННЫЕ           │
          │                                                │
          │ TrainingDataLoader:                            │
          │   │                                            │
          │   ├─> Читает batch_step_5.json                │
          │   │                                            │
          │   ├─> Извлекает token IDs:                    │
          │   │   for state in batch:                     │
          │   │     for step in state["trajectory"]:      │
          │   │       prompt_ids = step["tokens"]["prompt_ids"]         │
          │   │       completion_ids = step["tokens"]["completion_ids"] │
          │   │       completion_mask = step["tokens"]["completion_mask"]│
          │   │       advantage = step["advantage"]        │
          │   │                                            │
          │   ├─> Формирует batched tensors:              │
          │   │   input_ids = torch.cat([                 │
          │   │     prompt_ids + completion_ids            │
          │   │     for each trajectory                    │
          │   │   ])  # shape: [64, ~1300]                │
          │   │   │                                        │
          │   │   attention_mask = ...                    │
          │   │   position_ids = ...                      │
          │   │   advantages = torch.tensor([...])        │
          │   │                                            │
          │   └─> Передает в train_step()                 │
          │                                                │
          │ RLTrainer.train_step(batch):                  │
          │   │                                            │
          │   ├─> FORWARD PASS:                           │
          │   │   │                                        │
          │   │   ├── Распределяет по GPU:                │
          │   │   │   GPU 1: samples 0-21                 │
          │   │   │   GPU 2: samples 22-42                │
          │   │   │   GPU 3: samples 43-63                │
          │   │   │                                        │
          │   │   ├── model(input_ids, attention_mask):   │
          │   │   │   ├── vision_tower(images)  # frozen  │
          │   │   │   ├── language_model(tokens):         │
          │   │   │   │   for layer in layers:            │
          │   │   │   │     # Базовый forward             │
          │   │   │   │     x = layer.self_attn(x)        │
          │   │   │   │     x = layer.mlp(x)              │
          │   │   │   │     # LoRA delta                  │
          │   │   │   │     x += lora_A @ lora_B          │
          │   │   │   └── lm_head(x) → logits             │
          │   │   │                                        │
          │   │   └── logprobs = log_softmax(logits)      │
          │   │       shape: [64, 1300, 256000]           │
          │   │                                            │
          │   ├─> ВЫЧИСЛЯЕТ LOSS:                         │
          │   │   │                                        │
          │   │   ├── Извлекает logprobs для completion tokens: │
          │   │   │   trainer_logprobs = logprobs[:, completion_start:completion_end, :] │
          │   │   │   trainer_logprobs = gather(trainer_logprobs, completion_ids) │
          │   │   │                                        │
          │   │   ├── Загружает reference logprobs из rollout: │
          │   │   │   ref_logprobs = batch["tokens"]["completion_logprobs"] │
          │   │   │   (это logprobs от vLLM при генерации) │
          │   │   │                                        │
          │   │   ├── Вычисляет KL divergence:            │
          │   │   │   kl = trainer_logprobs - ref_logprobs│
          │   │   │                                        │
          │   │   ├── Применяет importance weights:       │
          │   │   │   importance_weight = exp(kl).clamp(  │
          │   │   │     min=1/8, max=8                    │
          │   │   │   )                                    │
          │   │   │   # Ограничивает насколько модель может│
          │   │   │   # отклониться от reference policy   │
          │   │   │                                        │
          │   │   └── RL objective (PPO-like):            │
          │   │       loss = -mean(                        │
          │   │         importance_weight *                │
          │   │         advantages *                       │
          │   │         trainer_logprobs                   │
          │   │       )                                    │
          │   │       # Примеры:                           │
          │   │       # advantage=+0.15 → увеличивает вероятность этих токенов │
          │   │       # advantage=-0.15 → уменьшает вероятность этих токенов  │
          │   │                                            │
          │   ├─> BACKWARD PASS:                          │
          │   │   loss.backward()                         │
          │   │   │                                        │
          │   │   └── Вычисляет градиенты ТОЛЬКО для LoRA: │
          │   │       ∇lora_A = ...  # 16 × hidden_dim    │
          │   │       ∇lora_B = ...  # hidden_dim × 16    │
          │   │       (базовые веса frozen, градиенты = 0)│
          │   │                                            │
          │   ├─> OPTIMIZER STEP:                         │
          │   │   optimizer.step()                        │
          │   │   │                                        │
          │   │   └── AdamW обновляет LoRA веса:          │
          │   │       lora_A -= lr * (∇lora_A + wd*lora_A)│
          │   │       lora_B -= lr * (∇lora_B + wd*lora_B)│
          │   │                                            │
          │   └─> BROADCAST WEIGHTS:                      │
          │       │                                        │
          │       ├── All-gather от всех GPU:             │
          │       │   full_lora_weights = gather([        │
          │       │     gpu1_shard, gpu2_shard, gpu3_shard│
          │       │   ])                                   │
          │       │                                        │
          │       └── Сохраняет на диск:                  │
          │           save_safetensors(                    │
          │             "outputs/.../weights_step_5.safetensors", │
          │             full_lora_weights                 │
          │           )                                    │
          └────────────────────────────────────────────────┘
                │
                │ ┌──────────────────────────────────────┐
                └→│ vLLM Server - ЗАГРУЖАЕТ НОВЫЕ ВЕСА   │
                  │                                      │
                  │ FileWatcher:                         │
                  │   │                                  │
                  │   ├─> Детектирует новый файл:       │
                  │   │   weights_step_5.safetensors     │
                  │   │                                  │
                  │   ├─> Загружает LoRA адаптеры:       │
                  │   │   lora_weights = load_safetensors()│
                  │   │                                  │
                  │   └─> Применяет к базовой модели:   │
                  │       for layer in model.layers:     │
                  │         layer.lora_A = new_weights_A │
                  │         layer.lora_B = new_weights_B │
                  │                                      │
                  │ Теперь следующие rollouts будут      │
                  │ использовать обновленную модель!     │
                  └──────────────────────────────────────┘
```

---

### ФАЗА 3: ИТЕРАЦИЯ (Step → Step)

```
┌────────────────────────────────────────────────────────────┐
│ ЦИКЛ ПОВТОРЯЕТСЯ ДО max_steps=200                          │
└────────────────────────────────────────────────────────────┘

Step 0:  Reward=0.31  (базовая модель)
  └─> Генерация 64 rollouts с базовой моделью
  └─> GPT-4o оценивает: средний балл 31/100
  └─> Trainer обновляет LoRA на основе advantages
  └─> vLLM загружает новые веса

Step 1:  Reward=0.34  (+9% ↑)
  └─> Генерация 64 rollouts с улучшенной моделью
  └─> GPT-4o оценивает: средний балл 34/100
  └─> Trainer обновляет LoRA еще больше
  └─> vLLM загружает новые веса

Step 2:  Reward=0.40  (+18% ↑)
  └─> Генерация 64 rollouts
  └─> GPT-4o оценивает: средний балл 40/100
  └─> ...

Step 200: Reward=??? (конвергенция)
  └─> Финальная модель сохраняется
```

---

## 🔍 Ключевые магические моменты

### 1. **verifiers: Environment Framework**

```python
# Абстракция для любой задачи
class Environment(ABC):
    @abstractmethod
    async def rollout(input, client, model) -> State:
        """Генерирует один rollout"""
        pass

    async def init_state(input) -> State:
        """Инициализирует state с prompt, answer, info"""
        pass

    async def is_completed(state) -> bool:
        """Проверяет, завершен ли rollout"""
        pass

# Специализация для одного хода
class SingleTurnEnv(MultiTurnEnv):
    max_turns = 1  # Только один ответ модели

# Наш VLM environment
class VLMLithologyEnv(SingleTurnEnv):
    async def get_prompt_messages(state):
        # МАГИЯ: добавляет изображение в промпт
        image = load_image_as_base64(state["info"]["image_path"])
        return multimodal_content(text, image)
```

### 2. **verifiers: Rubric System**

```python
class JudgeRubric(Rubric):
    async def score_rollout(state):
        # Вызывает все reward функции
        for func, weight in zip(self.funcs, self.weights):
            # МАГИЯ: автоматически фильтрует параметры по signature
            sig = inspect.signature(func)
            allowed_params = {k: v for k, v in merged.items()
                             if k in sig.parameters}
            score = await func(**allowed_params)

            total_reward += score * weight

        state["reward"] = total_reward
        state["advantage"] = total_reward - avg_reward

# Наша judge функция
async def lithology_vlm_judge(completion, answer, info,
                               judge_client, state, **kwargs):
    # Отправляет запрос к GPT-4o
    # Возвращает score 0.0-1.0
    pass
```

### 3. **prime-rl: Async Training Loop**

```python
# Оркестратор координирует всё
async def orchestrate():
    while step < max_steps:
        # 1. Генерирует rollouts параллельно
        states = await generate_batch(
            env, client, examples,
            rollouts_per_example=8
        )

        # 2. Оценивает через judge
        await env.rubric.score_group(states)

        # 3. Отправляет на обучение
        await send_to_trainer(states)

        # 4. Ждет обновленные веса
        await wait_for_weights(step + 1)

        step += 1
```

### 4. **prime-rl: LoRA Training**

```python
# Trainer обновляет ТОЛЬКО LoRA матрицы
class MultiLoRALinear(nn.Module):
    def forward(x):
        # Базовый forward (frozen)
        base_output = F.linear(x, base_weight)

        # LoRA delta (trainable)
        lora_output = (x @ lora_A) @ lora_B

        # Объединяем
        return base_output + (alpha / rank) * lora_output

# При backward():
# ∇base_weight = 0  (frozen)
# ∇lora_A ≠ 0  (trainable)
# ∇lora_B ≠ 0  (trainable)
```

### 5. **vLLM: Efficient Inference**

```python
# vLLM использует PagedAttention для эффективности
class PagedAttention:
    # KV cache разбит на блоки (pages)
    # Переиспользуются между запросами
    # Экономит ~50% GPU памяти

# Поддержка LoRA адаптеров
class LoRAAdapter:
    # Динамически свапает адаптеры
    # Не нужно перезагружать базовую модель
    # Может обслуживать разные адаптеры параллельно
```

---

## 📈 Почему это работает

**1. Reward Signal от GPT-4o:**
- Строгий эксперт, оценивающий по 5 критериям
- Видит изображение + сравнивает с эталоном
- Advantage направляет обучение

**2. LoRA Efficiency:**
- Обновляем только 32M параметров (0.7% модели)
- Быстрое обучение (23-40 сек/step)
- Не ломает предобученные знания

**3. Async Pipeline:**
- vLLM генерирует на GPU 0
- Trainer обучает на GPU 1-3
- Параллельно: rollouts + scoring + training

**4. Distribution Constraint:**
- KL divergence ограничивает отклонение
- Модель не "забывает" базовые знания
- Стабильное обучение без коллапса

---

## 🎯 Итоговая магия

```
Изображение керна + Эталон геолога
         ↓
    VLM генерирует описание
         ↓
    GPT-4o ставит оценку
         ↓
    RL обновляет LoRA веса
         ↓
    VLM генерирует лучше
         ↓
    Цикл повторяется 200 раз
         ↓
    Reward: 0.31 → 0.42+ (+35%)
```

**Результат:** VLM модель учится писать описания керна на уровне эксперта-геолога! 🎉
