"""
app.py — Hugging Face Spaces demo for Traffic Signal Control RL agent.
Runs as a Gradio app showing the agent on all three task difficulties.
"""
import gradio as gr
import torch
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env.traffic_env import make_env
from env.models import TASKS
from agent.agent import Agent

MODEL_PATH = "traffic_model.pt"


def load_agent():
    agent = Agent(state_size=4, action_size=2)
    if os.path.exists(MODEL_PATH):
        agent.model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        agent.model.eval()
    agent.epsilon = 0.0
    return agent


def run_episode(task_id: str, seed: int = 42):
    agent  = load_agent()
    env    = make_env(task_id)
    task   = TASKS[task_id]

    state, _ = env.reset(seed=seed)
    done     = False
    total    = 0.0
    log      = []
    step     = 0

    while not done and step < 200:
        action                        = agent.act(state)
        state, reward, term, trunc, info = env.step(action)
        done   = term or trunc
        total += reward
        step  += 1

        signal = "🟢 NS Green" if action == 0 else "🟢 EW Green"
        log.append(
            f"Step {step:3d} | {signal} | "
            f"N={int(state[0])} S={int(state[1])} E={int(state[2])} W={int(state[3])} | "
            f"total={int(info['total_cars'])} | reward={reward:.1f}"
        )

    score  = task.score(total)
    passed = total >= task.pass_threshold
    status = "✅ PASSED" if passed else "❌ FAILED"

    summary = (
        f"\n{'='*60}\n"
        f"Task:          {task_id.upper()}\n"
        f"Total Reward:  {total:.2f}\n"
        f"Score:         {score:.4f} / 1.0\n"
        f"Threshold:     {task.pass_threshold}\n"
        f"Result:        {status}\n"
        f"{'='*60}"
    )

    return "\n".join(log) + summary


def run_all_tasks(seed: int = 42):
    out = []
    for task_id in ["easy", "medium", "hard"]:
        out.append(f"\n{'#'*60}")
        out.append(f"# TASK: {task_id.upper()}")
        out.append(f"{'#'*60}")
        out.append(run_episode(task_id, seed=seed))
    return "\n".join(out)


# ── Gradio UI ──────────────────────────────────────────────────────────────
with gr.Blocks(title="Traffic Signal Control RL") as demo:
    gr.Markdown("""
    # 🚦 Traffic Signal Control — DQN Agent
    A Deep Q-Network agent trained to minimize congestion at a 4-way intersection.
    Select a difficulty level and run the agent for one episode.
    """)

    with gr.Row():
        task_dropdown = gr.Dropdown(
            choices=["easy", "medium", "hard", "all"],
            value="medium",
            label="Task Difficulty"
        )
        seed_input = gr.Number(value=42, label="Random Seed", precision=0)
        run_btn    = gr.Button("▶ Run Episode", variant="primary")

    output_box = gr.Textbox(label="Episode Log", lines=30, max_lines=50)

    def on_run(task, seed):
        if task == "all":
            return run_all_tasks(int(seed))
        return run_episode(task, int(seed))

    run_btn.click(fn=on_run, inputs=[task_dropdown, seed_input], outputs=output_box)

    gr.Markdown("""
    ### Environment Details
    | | |
    |---|---|
    | **Observation** | [N, S, E, W] car queue lengths (float32, 0–20) |
    | **Actions** | 0 = NS Green, 1 = EW Green |
    | **Reward** | -total_cars + cars_cleared (penalties for switching & overflow) |
    | **Tasks** | Easy (λ=0.8), Medium (λ=1.5), Hard (λ=2.5) |
    """)

demo.launch()
