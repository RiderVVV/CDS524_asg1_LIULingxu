from __future__ import annotations

import argparse
import statistics
import time
from typing import Dict, List, Tuple

from game_env import ACTION_NAMES, ObstacleChaseEnv
from q_learning_agent import QLearningAgent


def outcome_label(info: Dict[str, object]) -> str:
    if info["success"]:
        return "success"
    if info["collision"]:
        return "collision"
    return "step limit"


def train_agent(
    env: ObstacleChaseEnv,
    agent: QLearningAgent,
    episodes: int,
) -> List[Dict[str, int | float]]:
    # Keep a simple history so it is easy to report training results later.
    history: List[Dict[str, int | float]] = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        success = False
        collision = False

        while True:
            action = agent.choose_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)

            total_reward += reward
            state = next_state

            if done:
                success = bool(info["success"])
                collision = bool(info["collision"])
                break

        agent.decay_epsilon()
        history.append(
            {
                "episode": episode,
                "reward": total_reward,
                "steps": env.step_count,
                "success": int(success),
                "collision": int(collision),
            }
        )

    return history


def evaluate_agent(
    env: ObstacleChaseEnv,
    agent: QLearningAgent,
    episodes: int,
) -> Dict[str, float]:
    rewards: List[float] = []
    steps: List[int] = []
    successes = 0
    collisions = 0

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0.0

        while True:
            action = agent.choose_action(state, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward
            if done:
                successes += int(bool(info["success"]))
                collisions += int(bool(info["collision"]))
                steps.append(env.step_count)
                rewards.append(total_reward)
                break

    return {
        "avg_reward": statistics.fmean(rewards),
        "avg_steps": statistics.fmean(steps),
        "success_rate": successes / episodes,
        "collision_rate": collisions / episodes,
    }


def print_training_summary(history: List[Dict[str, int | float]], window: int, epsilon: float) -> None:
    recent = history[-window:] if len(history) >= window else history
    rewards = [item["reward"] for item in recent]
    steps = [item["steps"] for item in recent]
    successes = [item["success"] for item in recent]

    print("Training complete")
    print(f"Episodes: {len(history)}")
    print(f"Final epsilon: {epsilon:.3f}")
    print(
        f"Training (last {len(recent)} eps) | avg_reward={statistics.fmean(rewards):.2f}, "
        f"avg_steps={statistics.fmean(steps):.2f}, "
        f"success_rate={statistics.fmean(successes) * 100:.1f}%"
    )


def run_ascii_demo(env: ObstacleChaseEnv, agent: QLearningAgent, delay: float) -> Dict[str, float | str]:
    state = env.reset()
    total_reward = 0.0

    print("\nASCII demo")
    print(env.render_ascii())
    time.sleep(delay)

    while True:
        action = agent.choose_action(state, training=False)
        state, reward, done, info = env.step(action)
        total_reward += reward

        print("\nAction:", ACTION_NAMES[action], "| Reward:", f"{reward:.1f}")
        print(env.render_ascii())
        time.sleep(delay)

        if done:
            outcome = outcome_label(info)
            print(f"\nDemo finished with {outcome}. Total reward: {total_reward:.1f}")
            return {
                "steps": float(env.step_count),
                "total_reward": total_reward,
                "outcome": outcome,
            }


def run_tk_demo(env: ObstacleChaseEnv, agent: QLearningAgent, delay_ms: int) -> Dict[str, int]:
    # The Tk window is only for showing the learned policy after training finishes.
    try:
        import tkinter as tk
    except ImportError as exc:
        raise RuntimeError("Tkinter is not available in this Python installation.") from exc

    cell_size = 70
    width = env.grid_size * cell_size
    board_height = env.grid_size * cell_size
    panel_height = 140
    height = board_height + panel_height

    root = tk.Tk()
    root.title("Q-Learning Obstacle Chase")
    canvas = tk.Canvas(root, width=width, height=height, bg="white")
    canvas.pack()

    state = env.encode_state()
    total_reward = 0.0
    last_action = "WAIT"
    screen_state = "menu"
    timer_id: str | None = None
    last_result: Dict[str, int | float | str] = {
        "steps": 0,
        "total_reward": 0.0,
        "outcome": "window closed",
    }
    session_stats: Dict[str, int] = {
        "runs": 0,
        "wins": 0,
        "collisions": 0,
        "step_limits": 0,
    }

    def cancel_timer() -> None:
        nonlocal timer_id
        if timer_id is not None:
            root.after_cancel(timer_id)
            timer_id = None

    def set_status_lines(lines: List[str]) -> None:
        base_y = board_height + 20
        for index, line in enumerate(lines):
            canvas.create_text(
                width / 2,
                base_y + index * 24,
                text=line,
                fill="#1f1f1f",
                font=("Arial", 12, "bold" if index == 0 else "normal"),
            )

    def draw_grid() -> None:
        canvas.delete("all")
        canvas.create_rectangle(0, 0, width, board_height, fill="#f6f6f6", outline="")
        for index in range(env.grid_size + 1):
            offset = index * cell_size
            canvas.create_line(offset, 0, offset, board_height, fill="#cccccc")
            canvas.create_line(0, offset, width, offset, fill="#cccccc")

        canvas.create_rectangle(0, board_height, width, height, fill="#ffffff", outline="#dddddd")

        def draw_cell(position: Tuple[int, int], color: str, text: str, font_size: int = 16) -> None:
            x0 = position[0] * cell_size + 6
            y0 = position[1] * cell_size + 6
            x1 = x0 + cell_size - 12
            y1 = y0 + cell_size - 12
            canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline="")
            canvas.create_text(
                (x0 + x1) / 2,
                (y0 + y1) / 2,
                text=text,
                fill="white",
                font=("Arial", font_size, "bold"),
            )

        if env.agent == env.goal:
            draw_cell(env.goal, "#d4a017", "Win", font_size=15)
        else:
            draw_cell(env.goal, "#2e8b57", "Goal", font_size=12)
        for obstacle in env.obstacles:
            draw_cell(obstacle, "#cc4444", "Obs", font_size=14)
        if env.agent != env.goal:
            draw_cell(env.agent, "#3b6ee8", "AI", font_size=16)

    def draw_menu() -> None:
        canvas.delete("all")
        canvas.create_rectangle(0, 0, width, height, fill="#f7f7f7", outline="")
        canvas.create_rectangle(26, 26, width - 26, height - 26, outline="#222222", width=2)
        canvas.create_text(
            width / 2,
            85,
            text="Q-Learning Obstacle Chase",
            fill="#111111",
            font=("Arial", 22, "bold"),
        )
        menu_lines = [
            "Guide the AI to reach Goal while avoiding moving obstacles.",
            "Goal = target, Obs = obstacle, Win = success screen.",
            "The AI is controlled by the trained Q-learning policy.",
            "",
            "Press Enter to start",
            "Press R to restart after a run",
            "Press Esc to quit",
        ]
        for index, line in enumerate(menu_lines):
            if line.startswith("Press"):
                fill = "#111111"
            elif line:
                fill = "#333333"
            else:
                fill = "#333333"
            canvas.create_text(
                width / 2,
                150 + index * 28,
                text=line,
                fill=fill,
                font=("Arial", 13, "bold" if line.startswith("Press") else "normal"),
            )

    def draw_playing_screen() -> None:
        draw_grid()
        set_status_lines(
            [
                f"State: {screen_state.title()} | Goal: {env.goal}",
                f"Step: {env.step_count} | Last action: {last_action} | Total reward: {total_reward:.1f}",
                "Controls: Enter=start, R=restart, Esc=quit",
            ]
        )

        if screen_state == "finished":
            win_rate = session_stats["wins"] / session_stats["runs"] if session_stats["runs"] else 0.0
            canvas.create_rectangle(60, board_height / 2 - 70, width - 60, board_height / 2 + 70, fill="#ffffff", outline="#222222", width=2)
            heading = "You Win" if last_result["outcome"] == "success" else "Game Over"
            heading_fill = "#1c7c35" if last_result["outcome"] == "success" else "#a61b1b"
            canvas.create_text(
                width / 2,
                board_height / 2 - 30,
                text=heading,
                fill=heading_fill,
                font=("Arial", 24, "bold"),
            )
            canvas.create_text(
                width / 2,
                board_height / 2 + 5,
                text=f"Steps: {int(last_result['steps'])} | Total reward: {float(last_result['total_reward']):.1f}",
                fill="#222222",
                font=("Arial", 12),
            )
            canvas.create_text(
                width / 2,
                board_height / 2 + 32,
                text=(
                    f"Session runs: {session_stats['runs']} | "
                    f"Win rate: {win_rate * 100:.1f}%"
                ),
                fill="#222222",
                font=("Arial", 12),
            )
            canvas.create_text(
                width / 2,
                board_height / 2 + 56,
                text="Press R or Enter to start a new run",
                fill="#111111",
                font=("Arial", 12, "bold"),
            )

    def render() -> None:
        if screen_state == "menu":
            draw_menu()
        else:
            draw_playing_screen()

    def finish_episode(outcome: str) -> None:
        nonlocal screen_state
        cancel_timer()
        last_result["steps"] = env.step_count
        last_result["total_reward"] = total_reward
        last_result["outcome"] = outcome
        # Only finished runs go into the session summary.
        session_stats["runs"] += 1
        if outcome == "success":
            session_stats["wins"] += 1
        elif outcome == "collision":
            session_stats["collisions"] += 1
        else:
            session_stats["step_limits"] += 1
        screen_state = "finished"
        render()

    def start_episode() -> None:
        nonlocal state, total_reward, last_action, screen_state
        cancel_timer()
        state = env.reset()
        total_reward = 0.0
        last_action = "WAIT"
        screen_state = "playing"
        render()
        schedule_tick()

    def handle_exit() -> None:
        cancel_timer()
        root.destroy()

    def handle_keypress(event: object) -> None:
        key = getattr(event, "keysym", "").lower()
        if key == "escape":
            handle_exit()
        elif key in {"return", "kp_enter"}:
            if screen_state in {"menu", "finished"}:
                start_episode()
        elif key == "r":
            if screen_state in {"playing", "finished"}:
                start_episode()

    def tick() -> None:
        nonlocal state, total_reward, last_action, timer_id
        timer_id = None

        if screen_state != "playing":
            return

        action = agent.choose_action(state, training=False)
        last_action = ACTION_NAMES[action]
        state, reward, done, info = env.step(action)
        total_reward += reward
        render()

        if done:
            finish_episode(outcome_label(info))
            return

        schedule_tick()

    def schedule_tick() -> None:
        nonlocal timer_id
        cancel_timer()
        timer_id = root.after(delay_ms, tick)

    root.bind("<Key>", handle_keypress)
    root.protocol("WM_DELETE_WINDOW", handle_exit)
    render()
    root.mainloop()
    return session_stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and run a Q-learning obstacle chase game.")
    parser.add_argument("--episodes", type=int, default=1500, help="Training episodes.")
    parser.add_argument("--eval-episodes", type=int, default=200, help="Evaluation episodes.")
    parser.add_argument("--grid-size", type=int, default=6, help="Grid width/height.")
    parser.add_argument("--obstacles", type=int, default=2, help="Number of moving obstacles.")
    parser.add_argument("--max-steps", type=int, default=50, help="Episode step limit.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--ascii-demo", action="store_true", help="Run a terminal demo after training.")
    parser.add_argument("--tk-demo", action="store_true", help="Run a Tkinter visual demo after training.")
    parser.add_argument("--demo-delay", type=float, default=0.3, help="ASCII demo delay in seconds.")
    parser.add_argument("--tk-delay-ms", type=int, default=350, help="Tkinter demo delay in milliseconds.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    env = ObstacleChaseEnv(
        grid_size=args.grid_size,
        obstacle_count=args.obstacles,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    agent = QLearningAgent(action_count=len(ACTION_NAMES), seed=args.seed)

    history = train_agent(env, agent, args.episodes)
    print_training_summary(history, window=min(100, args.episodes), epsilon=agent.epsilon)

    eval_env = ObstacleChaseEnv(
        grid_size=args.grid_size,
        obstacle_count=args.obstacles,
        max_steps=args.max_steps,
        seed=args.seed + 1,
    )
    if not (args.ascii_demo or args.tk_demo):
        results = evaluate_agent(eval_env, agent, args.eval_episodes)
        print(
            "Evaluation | "
            f"avg_reward={results['avg_reward']:.2f}, "
            f"avg_steps={results['avg_steps']:.2f}, "
            f"success_rate={results['success_rate'] * 100:.1f}%, "
            f"collision_rate={results['collision_rate'] * 100:.1f}%"
        )

    if args.ascii_demo:
        demo_env = ObstacleChaseEnv(
            grid_size=args.grid_size,
            obstacle_count=args.obstacles,
            max_steps=args.max_steps,
            seed=None,
        )
        demo_result = run_ascii_demo(demo_env, agent, max(0.0, args.demo_delay))
        print(
            "ASCII demo result | "
            f"steps={int(demo_result['steps'])}, "
            f"total_reward={float(demo_result['total_reward']):.1f}, "
            f"outcome={demo_result['outcome']}"
        )

    if args.tk_demo:
        demo_env = ObstacleChaseEnv(
            grid_size=args.grid_size,
            obstacle_count=args.obstacles,
            max_steps=args.max_steps,
            seed=None,
        )
        print("Tk demo opens with a menu screen. Press Enter to start, R to restart, Esc to quit.")
        session_summary = run_tk_demo(demo_env, agent, max(50, args.tk_delay_ms))
        if session_summary["runs"] == 0:
            print("Tk session summary | no completed runs")
        else:
            win_rate = session_summary["wins"] / session_summary["runs"]
            print(
                "Tk session summary | "
                f"runs={session_summary['runs']}, "
                f"wins={session_summary['wins']}, "
                f"collisions={session_summary['collisions']}, "
                f"step_limits={session_summary['step_limits']}, "
                f"win_rate={win_rate * 100:.1f}%"
            )


if __name__ == "__main__":
    main()
