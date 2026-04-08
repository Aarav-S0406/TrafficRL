import torch
import time
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env.traffic_env import TrafficEnv
from agent.agent import Agent

env         = TrafficEnv(render_mode="human")
agent       = Agent(state_size=4, action_size=2)

agent.model.load_state_dict(torch.load("traffic_model.pt", map_location="cpu"))
agent.model.eval()
agent.epsilon = 0.0

state, info  = env.reset()             # Gym: returns (obs, info)
done         = False
total_reward = 0

print("\n--- TEST RUN START ---\n")

step = 0
while not done and step < 50:
    action = agent.act(state)
    next_state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    print(f"Step {step}")
    env.render()
    print(f"Action: {'NS Green' if action == 0 else 'EW Green'}")
    print(f"Reward: {reward:.3f}")
    print("-------------------")

    state        = next_state
    total_reward += reward
    step         += 1
    time.sleep(0.3)

print("\n--- TEST RUN END ---")
print(f"Total Reward: {total_reward:.2f}")
