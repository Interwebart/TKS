# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**rlvr** (Reinforcement Learning for Vision-Language Reasoning) is a workspace for training and evaluating Vision-Language Models (VLMs) using reinforcement learning on domain-specific tasks. The project uses the [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) framework to create custom environments for geological core sample lithology description.

**Primary Use Case:** Train VLMs to generate expert-level lithological descriptions of drill core samples from the Zhosabay (Жосабай) mining deposit in Kazakhstan.

## Technology Stack

- **Verifiers** - Environment framework for LLM training/evaluation
- **prime-rl** - Prime Intellect's RL training framework
- **Prime Inference API** - OpenAI-compatible API endpoints
- **Anthropic Claude** - Judge model for evaluation (claude-sonnet-4-20250514)
- **Pillow** - Image compression for VLM inputs
- **uv** - Python package manager

## Important: Reference AGENTS.md First

Before working on any task, **always read [AGENTS.md](AGENTS.md)** for comprehensive guidance on:
- Building environments with verifiers
- Dataset and rubric structure
- Tool environments and multi-turn interactions
- Environment lifecycle management

Also refer to [environments/AGENTS.md](environments/AGENTS.md) for detailed verifiers documentation.

## Common Commands

### Environment Management

```bash
# Install the core_lithology environment locally
prime env install core-lithology

# Install from environments hub
prime env install primeintellect/math-python
```

### Evaluation

```bash
# Run local evaluation (uses Prime Inference by default)
prime eval run core-lithology

# Run with specific model and parameters
prime eval run core-lithology -m gpt-4.1-mini -n 20 -r 3

# Run with environment-specific args
prime eval run core-lithology -a '{"max_samples": 50}'

# View evaluation results in terminal UI
prime eval tui
```

### Training with prime-rl

```bash
# Run RL training with a config file
prime train configs/prime-rl/lithology.toml

# Training configs are in configs/prime-rl/ and configs/lab/
```

## Project Structure

```
rlvr/
├── environments/          # Custom verifier environments
│   └── core_lithology/   # VLM lithology description environment
│       ├── core_lithology.py      # Main environment implementation
│       └── pyproject.toml         # Environment dependencies & metadata
├── configs/
│   ├── endpoints.py      # OpenAI-compatible API endpoint configurations
│   ├── lab/              # Example training configs
│   ├── prime-rl/         # Production training configs (lithology.toml)
│   └── rl/               # Additional RL configs
├── dataset/
│   ├── lithology_dataset.jsonl   # Training data (well, interval, image_path, answer)
│   └── zhsb/                      # Core sample images organized by well
├── qwen3_vl_rock_training/        # Supervised fine-tuning experiments
├── prime-rl/             # prime-rl framework (submodule/checkout)
└── main.py               # Placeholder entry point
```

## Architecture: core_lithology Environment

The `core_lithology` environment is a custom `VLMLithologyEnv` that extends `vf.SingleTurnEnv` with multimodal capabilities.

### Data Flow

1. **Dataset**: JSONL with columns `well`, `interval_from`, `interval_to`, `image_path`, `answer` (expert description)
2. **Prompt Construction**: System prompt + user message + compressed JPEG image (base64)
3. **Model Response**: VLM generates lithological description in Russian
4. **Judge Evaluation**: Claude Sonnet 4 scores response on 5 criteria (0-100 scale)

### Key Components

| Component | Purpose |
|-----------|---------|
| `VLMLithologyEnv` | Overrides `rollout()` to inject images into prompts |
| `LITHOLOGY_SYSTEM_PROMPT` | Expert geologist persona with examples |
| `LITHOLOGY_JUDGE_PROMPT` | 5-category rubric (lithotype, texture, alterations, fracturing, mineralization) |
| `lithology_vlm_judge()` | Async reward function using JudgeRubric |
| `compress_image()` | Resizes/compresses images to <1MB for VLM APIs |
| `find_well_directory()` | Handles well directory naming variations (with/without numeric prefixes) |

### Judge Rubric (100 points total)

- **Lithotype & Color** (20): Correct rock type identification (critical - wrong type = 0)
- **Texture & Structure** (20): Porphyritic structure, phenocryst description
- **Secondary Alterations** (20): Veining, alteration minerals, angles to core axis
- **Fracturing** (20): Fracture density (per 1 running meter), angles
- **Mineralization & Contacts** (20): Critical - do NOT hallucinate mineralization

### Critical Constraints

1. **Image Loading**: Images are loaded from `dataset/zhsb/{well}/...` with automatic well directory resolution
2. **Image Compression**: All images compressed to <1MB, max 1024px dimension before base64 encoding
3. **Russian Language**: All prompts, responses, and judge verdicts in Russian
4. **Strict Judge**: Judge penalizes hallucinated mineralization severely (auto-0 if not in reference)

## API Endpoints Configuration

The `configs/endpoints.py` file defines model aliases for Prime Inference and other providers. Common aliases:

- `sonnet`, `haiku`, `opus` - Anthropic Claude 4.5
- `qwen3-vl-30b-i`, `qwen3-vl-235b-t` - Qwen3 VLM models
- `gemini-3-pro`, `gemini-3-flash` - Google Gemini
- `gpt-4.1-mini`, `gpt-5-nano` - OpenAI models

API keys are loaded from environment variables (`PRIME_API_KEY`, `OPENAI_API_KEY`, etc.) via `.env` file.

## Training Configuration

Training configs in `configs/prime-rl/` use TOML format. Key sections:

```toml
model = "google/gemma-3-4b-it"    # Base model
max_steps = 200
batch_size = 64
rollouts_per_example = 8

[lora]                            # LoRA fine-tuning params
enabled = true
r = 16
alpha = 32

[[env]]                           # Environment specification
id = "core_lithology"
args = { max_samples = 200 }

[trainer]                         # Multi-GPU training setup
gpu_ids = [1, 2, 3]
learning_rate = 1e-5
```

## Environment Development Pattern

When creating or modifying environments:

1. **Dataset**: Must expose `prompt`, and optionally `answer`, `info` columns
2. **Rubric**: Use `JudgeRubric` for VLM tasks, add metrics with `add_metric()`
3. **State Management**: Judge verdict stored in `state["judge_verdict"]`, subscores in `state["judge_subscores"]`
4. **Multimodal**: Override `rollout()` to inject images into prompt before calling model
5. **Load Function**: Expose `load_environment(...)` with explicit kwargs for configurability

## Key Files Reference

- [environments/core_lithology/core_lithology.py](environments/core_lithology/core_lithology.py) - Main VLM environment (lines 226-387)
- [configs/endpoints.py](configs/endpoints.py) - API endpoint registry
- [configs/prime-rl/lithology.toml](configs/prime-rl/lithology.toml) - Production training config
- [dataset/lithology_dataset.jsonl](dataset/lithology_dataset.jsonl) - Training data
