---
title: Traffic Signal Control RL
emoji: 🚦
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# 🚦 Traffic Signal Control with Deep Q-Network

A Deep Q-Network (DQN) agent that learns to minimize congestion at a 4-way intersection by controlling traffic signals.

## Features

- **3 Difficulty Levels**: Easy (λ=0.8), Medium (λ=1.5), Hard (λ=2.5)
- **DQN Agent**: Neural network with experience replay
- **Real-time Simulation**: Watch the agent control traffic
- **Gradio Interface**: Easy-to-use web interface

## How to Use

1. Select a task difficulty
2. Choose a random seed (optional)
3. Click "Run Episode"
4. Watch the agent control traffic signals!

## Environment Details

- **State**: Queue lengths at North, South, East, West (0-20 cars)
- **Actions**: 0 = North-South green, 1 = East-West green
- **Reward**: -total_cars + cars_cleared (with penalties for switching & overflow)

### Observation Space
| Index | Meaning | Range |
|---|---|---|
| 0 | Cars queued — North | 0–20 |
| 1 | Cars queued — South | 0–20 |
| 2 | Cars queued — East  | 0–20 |
| 3 | Cars queued — West  | 0–20 |

`Box(low=0, high=20, shape=(4,), dtype=float32)`

### Action Space
| Action | Meaning |
|---|---|
| 0 | North-South Green |
| 1 | East-West Green |

`Discrete(2)`

### Reward Function
```
reward = -total_cars + cars_cleared
       - 2.0   (if signal switched this step)
       - 10.0  (if total cars > 50, overflow penalty)
```
Reward is always negative — closer to 0 means better performance.

---

## Tasks

| Task | Arrival Rate (λ) | Pass Threshold | Description |
|---|---|---|---|
| easy   | 0.8 | -50  | Low traffic, agent should keep queues short |
| medium | 1.5 | -120 | Moderate traffic, balanced signal switching |
| hard   | 2.5 | -250 | Heavy traffic, prevent overflow |

Scores are normalized to **0.0–1.0** per task.

---

## Project Structure

```
traffic_rl/
├── agent/
│   ├── agent.py        # DQN agent — vectorized batch training
│   └── dqn.py          # Neural network (3 linear layers)
├── env/
│   ├── traffic_env.py  # Gymnasium env + typed state()/typed_step()
│   └── models.py       # Pydantic typed models
├── app.py              # Gradio demo (HuggingFace Spaces)
├── train.py            # Training script
├── test.py             # Single episode test
├── baseline.py         # Reproducible baseline scores
├── graders.py          # Task graders (0.0–1.0 scores)
├── openenv.yaml        # OpenEnv spec
├── requirements.txt
└── Dockerfile
```

---

## Setup & Running

### Local
```bash
pip install -r requirements.txt

# Train
python train.py

# Test
python test.py

# Baseline scores
python baseline.py

# Grade trained agent
python graders.py
```

### Docker
```bash
# Build
docker build -t traffic-rl .

# Train (saves traffic_model.pt locally)
docker run -v ${PWD}:/app traffic-rl python train.py

# Run Gradio demo
docker run -p 7860:7860 -v ${PWD}:/app traffic-rl

# Baseline
docker run -v ${PWD}:/app traffic-rl python baseline.py
```

### docker-compose
```bash
docker-compose run train
docker-compose run test
```

---

## Deploy to Hugging Face Spaces

1. Create a new Space at huggingface.co → **Docker** SDK
2. Push this repo:
```bash
git init
git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/traffic-rl
git add .
git commit -m "initial commit"
git push origin main
```
3. Upload your trained `traffic_model.pt` to the Space files
4. The Space will build the Docker image and launch `app.py` automatically

---

## Results (example)

| Policy | Easy | Medium | Hard | Overall |
|---|---|---|---|---|
| Random | ~0.1 | ~0.1 | ~0.1 | ~0.1 |
| Always NS | ~0.3 | ~0.2 | ~0.1 | ~0.2 |
| Greedy Heuristic | ~0.6 | ~0.5 | ~0.3 | ~0.47 |
| Trained DQN | ~0.85 | ~0.75 | ~0.55 | ~0.72 |
