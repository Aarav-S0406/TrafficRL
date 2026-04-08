"""
graders.py — evaluates a trained agent on each task and returns 0.0–1.0 scores.
"""
import torch
import numpy as np
from typing import Dict

from env.traffic_env import make_env
from env.models import TASKS
from agent.agent import Agent


def grade_agent(agent: Agent,
                task_id: str,
                episodes: int = 20,
                seed: int = 42) -> Dict:
    """
    Run the agent on a task and return a graded result.

    Returns:
        {
            task_id:        str,
            mean_reward:    float,
            std_reward:     float,
            score:          float,   # 0.0 – 1.0
            passed:         bool,
        }
    """
    task    = TASKS[task_id]
    env     = make_env(task_id)
    rewards = []

    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total    = 0.0
        done     = False

        while not done:
            action                          = agent.act(state)
            state, reward, term, trunc, _   = env.step(action)
            total += reward
            done   = term or trunc

        rewards.append(total)

    env.close()

    mean_r = float(np.mean(rewards))
    std_r  = float(np.std(rewards))
    score  = task.score(mean_r)
    passed = mean_r >= task.pass_threshold

    return {
        "task_id":     task_id,
        "mean_reward": round(mean_r, 3),
        "std_reward":  round(std_r, 3),
        "score":       round(score, 4),
        "passed":      passed,
        "threshold":   task.pass_threshold,
    }


def grade_all(agent: Agent, episodes: int = 20, seed: int = 42) -> Dict:
    """Run grader on all three tasks and return combined results."""
    results = {}
    for task_id in ["easy", "medium", "hard"]:
        results[task_id] = grade_agent(agent, task_id, episodes=episodes, seed=seed)

    scores = [r["score"] for r in results.values()]
    results["overall_score"] = round(float(np.mean(scores)), 4)
    results["all_passed"]    = all(r["passed"] for r in results.values()
                                   if isinstance(r, dict))
    return results


if __name__ == "__main__":
    import json

    agent = Agent(state_size=4, action_size=4)
    agent.model.load_state_dict(
        torch.load("traffic_model.pt", map_location="cpu")
    )
    agent.epsilon = 0.0

    results = grade_all(agent)
    print(json.dumps(results, indent=2))
