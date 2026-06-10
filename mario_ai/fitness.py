from __future__ import annotations


def exam_fitness(distance: int, frames: int, did_win: bool) -> float:
    """Fitness formula used for the GA comparison."""

    distance_bonus = float(distance) ** 1.8
    time_penalty = float(frames) ** 1.5
    early_progress_bonus = min(max(float(distance) - 50.0, 0.0), 1.0) * 2500.0
    win_bonus = (10.0**6) if did_win else 0.0
    return max(distance_bonus - time_penalty + early_progress_bonus + win_bonus, 10.0**-5)


def dqn_selection_score(distance: int, frames: int, did_win: bool) -> float:
    """Score used to keep DQN checkpoints: first get far, then get fast."""

    distance_bonus = float(distance) ** 1.8
    if did_win:
        time_penalty = float(frames) ** 1.5
        return max(distance_bonus - time_penalty + 10.0**6, 10.0**-5)
    return max(distance_bonus, 10.0**-5)


def shaped_dqn_reward(
    raw_reward: float,
    info: dict,
    previous_x: int,
    done: bool,
) -> float:
    """Dense completion reward: move right, finish, and avoid wasting time."""

    x_pos = int(info.get("x_pos", 0))
    flag = bool(info.get("flag_get", False))
    progress = max(0, x_pos - previous_x)

    reward = 0.10 * min(progress, 12)
    reward -= 0.01
    if progress == 0:
        reward -= 0.03
    if done and not flag:
        reward -= 5.0
    if flag:
        reward += 50.0
    return float(max(-5.0, min(50.0, reward)))
