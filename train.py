import torch
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env.traffic_env import TrafficEnv
from agent.agent import Agent

env          = TrafficEnv()
state_size   = 4
action_size  = 2
agent        = Agent(state_size, action_size)
episodes     = 300

for ep in range(episodes):
    state, info = env.reset()          # Gym: returns (obs, info)
    total_reward = 0
    done         = False

    for step in range(200):
        action = agent.act(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        agent.remember(state, action, reward, next_state, done)
        agent.train(32)

        state        = next_state
        total_reward += reward

        if done:
            break

    # Decay epsilon once per episode
    agent.epsilon = max(0.01, agent.epsilon * 0.990)

    print(f"Episode:{ep}, Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.3f}")

    if ep % 50 == 0:
        torch.save(agent.model.state_dict(), "traffic_model.pt")
        print("Checkpoint saved")

torch.save(agent.model.state_dict(), "traffic_model.pt")
print("Model saved!")
