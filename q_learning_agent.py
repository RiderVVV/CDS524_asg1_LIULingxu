from __future__ import annotations

import random
from collections import defaultdict
from typing import DefaultDict, Dict, Iterable, List, Sequence, Tuple

State = Tuple[int, ...]


class QLearningAgent:
    """Basic tabular Q-learning agent used by the game."""

    def __init__(
        self,
        action_count: int,
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        if action_count < 1:
            raise ValueError("action_count must be at least 1")

        self.action_count = action_count
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)

        self.q_table: DefaultDict[State, List[float]] = defaultdict(self._blank_row)

    def choose_action(self, state: State, training: bool = True) -> int:
        # During training the agent still explores, otherwise it just exploits.
        if training and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.action_count)
        return self.best_action(state)

    def best_action(self, state: State) -> int:
        q_values = self.q_table[state]
        best_value = max(q_values)
        candidates = [index for index, value in enumerate(q_values) if value == best_value]
        return self.rng.choice(candidates)

    def update(self, state: State, action: int, reward: float, next_state: State, done: bool) -> None:
        # This is the usual Bellman-style Q-learning update.
        current = self.q_table[state][action]
        next_best = 0.0 if done else max(self.q_table[next_state])
        target = reward + self.gamma * next_best
        self.q_table[state][action] = current + self.alpha * (target - current)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def snapshot(self) -> Dict[State, Tuple[float, ...]]:
        return {state: tuple(values) for state, values in self.q_table.items()}

    def load_snapshot(self, data: Iterable[Tuple[State, Sequence[float]]]) -> None:
        self.q_table.clear()
        for state, values in data:
            self.q_table[state] = list(values)

    def _blank_row(self) -> List[float]:
        return [0.0 for _ in range(self.action_count)]
