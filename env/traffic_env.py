import numpy as np
import gymnasium as gym
from gymnasium import spaces

from env.models import TrafficObservation, TrafficAction, StepResult, TaskConfig, TASKS


class TrafficEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self,
                 max_cars:     int   = 20,
                 max_steps:    int   = 200,
                 arrival_rate: float = 1.5,
                 render_mode:  str   = None):
        super().__init__()
        self.max_cars     = max_cars
        self.max_steps    = max_steps
        self.arrival_rate = arrival_rate
        self.render_mode  = render_mode

        self.observation_space = spaces.Box(
            low=0, high=max_cars, shape=(4,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

        self._state      = None
        self.step_count  = 0
        self.prev_action = None

    # ── OpenEnv: typed state() ─────────────────────────────────────────────
    def state(self) -> TrafficObservation:
        """Return current environment state as a typed model."""
        if self._state is None:
            raise RuntimeError("Call reset() before state()")
        return TrafficObservation.from_array(self._state)

    # ── Gymnasium API ──────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._state      = self.np_random.integers(0, 10, size=4).astype(np.float32)
        self.step_count  = 0
        self.prev_action = None
        return self._state.copy(), {}

    def step(self, action: int):
        self.step_count += 1

        before   = float(np.sum(self._state))
        arrivals = self.np_random.poisson(self.arrival_rate, size=4).astype(np.float32)
        self._state += arrivals

        if action == 0:
            self._state[0] = max(0, self._state[0] - 3)
            self._state[1] = max(0, self._state[1] - 3)
        else:
            self._state[2] = max(0, self._state[2] - 3)
            self._state[3] = max(0, self._state[3] - 3)

        self._state = np.clip(self._state, 0, self.max_cars).astype(np.float32)

        after        = float(np.sum(self._state))
        cars_cleared = before - after
        reward       = -after + cars_cleared

        if self.prev_action is not None and action != self.prev_action:
            reward -= 2.0
        if after > 50:
            reward -= 10.0

        self.prev_action = action
        terminated       = False
        truncated        = self.step_count >= self.max_steps

        info = {
            "cars_cleared": cars_cleared,
            "total_cars":   after,
            "step":         self.step_count,
        }

        if self.render_mode == "human":
            self.render()

        return self._state.copy(), reward, terminated, truncated, info

    # ── OpenEnv: typed step wrapper ────────────────────────────────────────
    def typed_step(self, action: TrafficAction) -> StepResult:
        """Step using typed models — returns a StepResult."""
        obs, reward, terminated, truncated, info = self.step(action.signal)
        return StepResult(
            observation = TrafficObservation.from_array(obs),
            reward      = reward,
            terminated  = terminated,
            truncated   = truncated,
            info        = info,
        )

    def render(self):
        s = self._state
        print(f"N:{int(s[0])}  S:{int(s[1])}  E:{int(s[2])}  W:{int(s[3])}"
              f"  total={int(np.sum(s))}")

    def close(self):
        pass


# ── Factory: build env from task id ───────────────────────────────────────
def make_env(task_id: str = "medium", render_mode: str = None) -> TrafficEnv:
    """Create an environment pre-configured for a named task."""
    if task_id not in TASKS:
        raise ValueError(f"Unknown task '{task_id}'. Choose from: {list(TASKS)}")
    cfg = TASKS[task_id]
    return TrafficEnv(
        arrival_rate = cfg.arrival_rate,
        max_steps    = cfg.max_steps,
        render_mode  = render_mode,
    )
