"""
baseline.py — reproducible baseline scores for all three tasks.

Runs three policies:
  1. random      — random action each step
  2. always_ns   — always pick NS green (action 0)
  3. always_ew   — always pick EW green (action 1)
  4. trained     — loads traffic_model.pt if present

Usage:
    python baseline.py
    python baseline.py --model traffic_model.pt --episodes 50
"""
import argparse
import json
import os
import numpy as np
import torch

from env.traffic_env import make_env
from env.models import TASKS
from agent.agent import Agent


SEED     = 42
EPISODES = 100


def run_policy(policy_fn, task_id: str, episodes: int, seed: int) -> dict:
    task    = TASKS[task_id]
    env     = make_env(task_id)
    rewards = []

    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total    = 0.0
        done     = False

        while not done:
            action                        = policy_fn(state, env)
            state, r, term, trunc, _      = env.step(action)
            total += r
            done   = term or trunc

        rewards.append(total)

    env.close()
    mean_r = float(np.mean(rewards))
    return {
        "task_id":     task_id,
        "mean_reward": round(mean_r, 3),
        "std_reward":  round(float(np.std(rewards)), 3),
        "score":       round(task.score(mean_r), 4),
        "passed":      mean_r >= task.pass_threshold,
    }


def evaluate_policy(name: str, policy_fn, episodes: int, seed: int):
    print(f"\n{'='*50}")
    print(f"Policy: {name}")
    print(f"{'='*50}")
    all_scores = []

    for task_id in ["easy", "medium", "hard"]:
        result = run_policy(policy_fn, task_id, episodes, seed)
        all_scores.append(result["score"])
        status = "✅ PASS" if result["passed"] else "❌ FAIL"
        print(f"  [{task_id:6s}]  reward={result['mean_reward']:>10.2f} "
              f" score={result['score']:.4f}  {status}")

    print(f"  {'overall':8s}  score={np.mean(all_scores):.4f}")
    return all_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    type=str, default="traffic_model.pt")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--seed",     type=int, default=SEED)
    parser.add_argument("--json",     action="store_true", help="Output JSON")
    args = parser.parse_args()

    print(f"Baseline evaluation  |  seed={args.seed}  episodes={args.episodes}")

    results = {}

    # 1. Random policy
    evaluate_policy(
        "Random",
        lambda state, env: env.action_space.sample(),
        args.episodes, args.seed
    )

    # 2. Always NS green
    evaluate_policy(
        "Always NS Green",
        lambda state, env: 0,
        args.episodes, args.seed
    )

    # 3. Always EW green
    evaluate_policy(
        "Always EW Green",
        lambda state, env: 1,
        args.episodes, args.seed
    )

    # 4. Greedy heuristic (pick signal for busier direction)
    def greedy(state, env):
        ns_load = state[0] + state[1]
        ew_load = state[2] + state[3]
        return 0 if ns_load >= ew_load else 1

    evaluate_policy("Greedy Heuristic", greedy, args.episodes, args.seed)

    # 5. Trained DQN agent (if model exists)
    if os.path.exists(args.model):
        agent = Agent(state_size=4, action_size=2)
        agent.model.load_state_dict(torch.load(args.model, map_location="cpu"))
        agent.model.eval()
        agent.epsilon = 0.0

        evaluate_policy(
            f"Trained DQN ({args.model})",
            lambda state, env: agent.act(state),
            args.episodes, args.seed
        )
    else:
        print(f"\n⚠️  No trained model found at '{args.model}'. Run train.py first.")


if __name__ == "__main__":
    main()
