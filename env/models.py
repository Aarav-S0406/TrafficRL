from pydantic import BaseModel, Field
from typing import Tuple, Dict, Any
import numpy as np


class TrafficObservation(BaseModel):
    """Typed observation returned by the environment."""
    north: float = Field(..., ge=0, le=20, description="Cars queued on North approach")
    south: float = Field(..., ge=0, le=20, description="Cars queued on South approach")
    east:  float = Field(..., ge=0, le=20, description="Cars queued on East approach")
    west:  float = Field(..., ge=0, le=20, description="Cars queued on West approach")

    def to_array(self) -> np.ndarray:
        return np.array([self.north, self.south, self.east, self.west], dtype=np.float32)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "TrafficObservation":
        return cls(north=float(arr[0]), south=float(arr[1]),
                   east=float(arr[2]),  west=float(arr[3]))

    @property
    def total_cars(self) -> float:
        return self.north + self.south + self.east + self.west


class TrafficAction(BaseModel):
    """Typed action sent to the environment."""
    signal: int = Field(..., ge=0, le=1, description="0=NS Green, 1=EW Green")

    @property
    def label(self) -> str:
        return "NS Green" if self.signal == 0 else "EW Green"


class StepResult(BaseModel):
    """Typed result returned by step()."""
    observation: TrafficObservation
    reward:      float
    terminated:  bool
    truncated:   bool
    info:        Dict[str, Any]

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class TaskConfig(BaseModel):
    """Configuration for a specific task difficulty."""
    task_id:         str
    arrival_rate:    float
    max_steps:       int   = 200
    pass_threshold:  float
    worst_reward:    float
    best_reward:     float

    def score(self, episode_reward: float) -> float:
        """Normalize episode reward to 0.0–1.0."""
        s = (episode_reward - self.worst_reward) / (self.best_reward - self.worst_reward)
        return float(max(0.0, min(1.0, s)))


# Task definitions matching openenv.yaml
TASKS: Dict[str, TaskConfig] = {
    "easy": TaskConfig(
        task_id      = "easy",
        arrival_rate = 0.8,
        max_steps    = 200,
        pass_threshold = -50.0,
        worst_reward = -800.0,
        best_reward  = -20.0,
    ),
    "medium": TaskConfig(
        task_id      = "medium",
        arrival_rate = 1.5,
        max_steps    = 200,
        pass_threshold = -120.0,
        worst_reward = -1200.0,
        best_reward  = -50.0,
    ),
    "hard": TaskConfig(
        task_id      = "hard",
        arrival_rate = 2.5,
        max_steps    = 200,
        pass_threshold = -250.0,
        worst_reward = -2000.0,
        best_reward  = -100.0,
    ),
}
