from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

Position = Tuple[int, int]
State = Tuple[int, ...]

ACTION_DELTAS: Sequence[Position] = (
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
)
ACTION_NAMES = ("UP", "DOWN", "LEFT", "RIGHT")


class ObstacleChaseEnv:
    """Small grid environment for the obstacle-chase game."""

    def __init__(
        self,
        grid_size: int = 6,
        obstacle_count: int = 2,
        max_steps: int = 50,
        seed: int | None = None,
    ) -> None:
        if grid_size < 4:
            raise ValueError("grid_size must be at least 4")
        if obstacle_count < 1:
            raise ValueError("obstacle_count must be at least 1")
        if obstacle_count > grid_size * grid_size - 2:
            raise ValueError("obstacle_count is too large for the grid")

        self.grid_size = grid_size
        self.obstacle_count = obstacle_count
        self.max_steps = max_steps
        self.rng = random.Random(seed)

        self.agent: Position = (0, 0)
        self.goal: Position = (0, 0)
        self.obstacles: List[Position] = []
        self.obstacle_directions: List[Position] = []
        self.step_count = 0

    def reset(self) -> State:
        # Start a new round with fresh random positions.
        self.step_count = 0
        self.agent = self._random_position(set())
        self.goal = self._random_position({self.agent})

        occupied = {self.agent, self.goal}
        self.obstacles = []
        self.obstacle_directions = []

        for _ in range(self.obstacle_count):
            position = self._random_position(occupied)
            occupied.add(position)
            self.obstacles.append(position)
            self.obstacle_directions.append(self.rng.choice(tuple(ACTION_DELTAS)))

        return self.encode_state()

    def step(self, action: int) -> Tuple[State, float, bool, Dict[str, object]]:
        if action < 0 or action >= len(ACTION_DELTAS):
            raise ValueError(f"invalid action: {action}")

        self.step_count += 1
        reward = -1.0
        info: Dict[str, object] = {"success": False, "collision": False}

        old_distance = self._manhattan(self.agent, self.goal)
        old_obstacle_distance = self._nearest_obstacle_distance(self.agent)
        next_agent = self._apply_delta(self.agent, ACTION_DELTAS[action])
        invalid_move = not self._in_bounds(next_agent)
        if invalid_move:
            reward -= 2
            next_agent = self.agent

        self.agent = next_agent

        if self.agent in self.obstacles:
            reward -= 20
            info["collision"] = True
            return self.encode_state(), reward, True, info

        if self.agent == self.goal:
            reward += 20
            info["success"] = True
            return self.encode_state(), reward, True, info

        new_distance = self._manhattan(self.agent, self.goal)
        if new_distance < old_distance:
            reward += 2
        elif new_distance > old_distance:
            reward -= 2

        new_obstacle_distance = self._nearest_obstacle_distance(self.agent)
        if new_obstacle_distance <= 1:
            reward -= 4
        elif new_obstacle_distance < old_obstacle_distance:
            reward -= 1.5
        elif new_obstacle_distance > old_obstacle_distance:
            reward += 0.5

        self._move_obstacles()

        if self.agent in self.obstacles:
            reward -= 20
            info["collision"] = True
            return self.encode_state(), reward, True, info

        if self.step_count >= self.max_steps:
            reward -= 10
            return self.encode_state(), reward, True, info

        return self.encode_state(), reward, False, info

    def encode_state(self) -> State:
        # I keep the state small here so the Q-table does not blow up.
        goal_dx = self._sign(self.goal[0] - self.agent[0])
        goal_dy = self._sign(self.goal[1] - self.agent[1])

        obstacle_dx = 0
        obstacle_dy = 0
        obstacle_distance = 3
        if self.obstacles:
            nearest = min(self.obstacles, key=lambda position: self._manhattan(position, self.agent))
            distance = self._manhattan(nearest, self.agent)
            obstacle_dx = self._sign(nearest[0] - self.agent[0])
            obstacle_dy = self._sign(nearest[1] - self.agent[1])
            obstacle_distance = min(3, distance)

        danger_flags = []
        occupied = set(self.obstacles)
        for delta in ACTION_DELTAS:
            candidate = self._apply_delta(self.agent, delta)
            danger_flags.append(int((not self._in_bounds(candidate)) or candidate in occupied))

        return (goal_dx, goal_dy, obstacle_dx, obstacle_dy, obstacle_distance, *danger_flags)

    def render_ascii(self) -> str:
        rows: List[str] = []
        obstacle_positions = set(self.obstacles)
        for y in range(self.grid_size):
            cells: List[str] = []
            for x in range(self.grid_size):
                position = (x, y)
                if position == self.agent and position == self.goal:
                    cells.append(f"{'Win':^4}")
                elif position == self.agent:
                    cells.append(f"{'AI':^4}")
                elif position == self.goal:
                    cells.append(f"{'Goal':^4}")
                elif position in obstacle_positions:
                    cells.append(f"{'Obs':^4}")
                else:
                    cells.append(f"{'..':^4}")
            rows.append(" ".join(cells))
        return "\n".join(rows)

    @staticmethod
    def action_name(action: int) -> str:
        return ACTION_NAMES[action]

    def _move_obstacles(self) -> None:
        # Obstacles just patrol and bounce; they do not actively chase the AI.
        updated_positions: List[Position] = []
        updated_directions: List[Position] = []
        occupied = set()

        for position, direction in zip(self.obstacles, self.obstacle_directions):
            next_position = self._apply_delta(position, direction)
            next_direction = direction

            if not self._can_place_obstacle(next_position, occupied):
                bounced = (-direction[0], -direction[1])
                next_direction = bounced
                next_position = self._apply_delta(position, bounced)

                if not self._can_place_obstacle(next_position, occupied):
                    next_position = position

            updated_positions.append(next_position)
            updated_directions.append(next_direction)
            occupied.add(next_position)

        self.obstacles = updated_positions
        self.obstacle_directions = updated_directions

    def _can_place_obstacle(self, position: Position, occupied: set[Position]) -> bool:
        return self._in_bounds(position) and position != self.goal and position not in occupied

    def _random_position(self, occupied: set[Position]) -> Position:
        while True:
            candidate = (
                self.rng.randrange(self.grid_size),
                self.rng.randrange(self.grid_size),
            )
            if candidate not in occupied:
                return candidate

    def _in_bounds(self, position: Position) -> bool:
        return 0 <= position[0] < self.grid_size and 0 <= position[1] < self.grid_size

    @staticmethod
    def _apply_delta(position: Position, delta: Position) -> Position:
        return position[0] + delta[0], position[1] + delta[1]

    @staticmethod
    def _manhattan(left: Position, right: Position) -> int:
        return abs(left[0] - right[0]) + abs(left[1] - right[1])

    def _nearest_obstacle_distance(self, position: Position) -> int:
        if not self.obstacles:
            return self.grid_size * 2
        return min(self._manhattan(position, obstacle) for obstacle in self.obstacles)

    @staticmethod
    def _sign(value: int) -> int:
        if value > 0:
            return 1
        if value < 0:
            return -1
        return 0
