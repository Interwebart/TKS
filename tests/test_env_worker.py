#!/usr/bin/env python3
"""Test environment worker to see actual errors"""
import asyncio
import sys
import os

# Setup paths
sys.path.insert(0, "/home/dastrix/workspace/tauken/rlvr/environments/core_lithology")

# Load env vars from environment (export before running)
# Required: ANTHROPIC_API_KEY, OPENAI_API_KEY
assert os.environ.get("ANTHROPIC_API_KEY"), "Set ANTHROPIC_API_KEY"
assert os.environ.get("OPENAI_API_KEY"), "Set OPENAI_API_KEY"

from core_lithology import load_environment
from openai import AsyncOpenAI

async def main():
    print("Loading environment...")
    env = load_environment(max_samples=2)

    print("Creating OpenAI client...")
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

    # Create judge client (same way as orchestrator does)
    judge_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])

    print("Running 2 rollouts...")
    for i, example in enumerate(env.dataset):
        print(f"\n=== Rollout {i+1}/2 ===")
        try:
            # Rollout
            state = await env.rollout(
                input=example,
                client=client,
                model="google/gemma-3-4b-it",
                sampling_args={"max_tokens": 512, "temperature": 0.7}
            )
            print(f"✅ Rollout OK (trajectory: {len(state.get('trajectory', []))})")

            # Score using rubric (this is what orchestrator does)
            import asyncio
            semaphore = asyncio.Semaphore(1)

            try:
                await env.rubric.score_rollout(state, score_sem=semaphore)
                print(f"✅ Scoring OK - reward: {state.get('reward', 0):.2f}")
                print(f"   Metrics: {state.get('metrics', {})}")
            except Exception as e:
                print(f"❌ Scoring error: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()

        except Exception as e:
            print(f"❌ Rollout error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            break

    print("\n✅ Test completed!")

if __name__ == "__main__":
    asyncio.run(main())
