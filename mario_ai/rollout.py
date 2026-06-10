from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from mario_ai.config import EnvConfig, TileConfig
from mario_ai.env import MarioEnv
from mario_ai.features import observation_vector
from mario_ai.fitness import exam_fitness


@dataclass
class RolloutResult:
    fitness: float
    x_pos: int
    frames: int
    did_win: bool
    died: bool


def run_policy(
    model,
    env_cfg: EnvConfig,
    tile_cfg: TileConfig,
    device: torch.device,
    seed: int,
    render: bool = False,
    delay: float = 0.0,
) -> RolloutResult:
    env = MarioEnv(env_cfg.world, env_cfg.stage, env_cfg.action_set)
    obs, info = env.reset(seed=seed)
    best_x = 0
    last_progress_frame = 0
    done = False
    did_win = False
    frame = 0

    model.eval()
    with torch.no_grad():
        while frame < env_cfg.max_steps:
            if render:
                env.render()
                if delay:
                    time.sleep(delay)

            state = observation_vector(obs, info, tile_cfg, env.ram)
            tensor = torch.as_tensor(state[None], dtype=torch.float32, device=device)
            action = int(model(tensor).argmax(dim=1).item())

            for _ in range(max(1, env_cfg.action_repeat)):
                obs, _, done, info = env.step(action)
                frame += 1
                x_pos = int(info.get("x_pos", 0))
                did_win = bool(info.get("flag_get", False))
                if x_pos > best_x:
                    best_x = x_pos
                    last_progress_frame = frame
                if done or did_win or frame >= env_cfg.max_steps:
                    break

            if done or did_win or frame - last_progress_frame >= env_cfg.stall_limit:
                break

    env.close()
    return RolloutResult(
        fitness=exam_fitness(best_x, frame, did_win),
        x_pos=best_x,
        frames=frame,
        did_win=did_win,
        died=done and not did_win,
    )


def run_action_sequence(
    actions,
    env_cfg: EnvConfig,
    seed: int,
    render: bool = False,
    delay: float = 0.0,
) -> RolloutResult:
    env = MarioEnv(env_cfg.world, env_cfg.stage, env_cfg.action_set)
    try:
        return run_action_sequence_in_env(env, actions, env_cfg, seed, render, delay)
    finally:
        env.close()


def run_action_sequence_in_env(
    env: MarioEnv,
    actions,
    env_cfg: EnvConfig,
    seed: int,
    render: bool = False,
    delay: float = 0.0,
) -> RolloutResult:
    env.reset(seed=seed)
    best_x = 0
    last_progress_frame = 0
    done = False
    did_win = False
    frame = 0

    for action in actions:
        if frame >= env_cfg.max_steps:
            break
        if render:
            env.render()
            if delay:
                time.sleep(delay)

        for _ in range(max(1, env_cfg.action_repeat)):
            _, _, done, info = env.step(int(action))
            frame += 1
            x_pos = int(info.get("x_pos", 0))
            did_win = bool(info.get("flag_get", False))
            if x_pos > best_x:
                best_x = x_pos
                last_progress_frame = frame
            if done or did_win or frame >= env_cfg.max_steps:
                break

        if done or did_win or frame - last_progress_frame >= env_cfg.stall_limit:
            break

    return RolloutResult(
        fitness=exam_fitness(best_x, frame, did_win),
        x_pos=best_x,
        frames=frame,
        did_win=did_win,
        died=done and not did_win,
    )


def random_action(action_count: int) -> int:
    return int(np.random.randint(action_count))
