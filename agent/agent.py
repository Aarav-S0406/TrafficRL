import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np

from agent.dqn import DQN

class Agent:
    def __init__(self, state_size, action_size):
        self.model     = DQN(state_size, action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.loss_fn   = nn.MSELoss()

        self.memory  = []
        self.gamma   = 0.95
        self.epsilon = 1.0

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 1)
        state    = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.model(state)
        return torch.argmax(q_values).item()

    def remember(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))
        if len(self.memory) > 10000:
            self.memory.pop(0)

    def train(self, batch_size=32):
        if len(self.memory) < batch_size:
            return

        batch         = random.sample(self.memory, batch_size)
        s, a, r, s2, dones = zip(*batch)

        s     = torch.FloatTensor(np.array(s))
        s2    = torch.FloatTensor(np.array(s2))
        a     = torch.LongTensor(a)
        r     = torch.FloatTensor(r)
        dones = torch.FloatTensor(dones)

        q_values  = self.model(s)
        current_q = q_values.gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            max_next_q = self.model(s2).max(1)[0]
            target_q   = r + self.gamma * max_next_q * (1 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
