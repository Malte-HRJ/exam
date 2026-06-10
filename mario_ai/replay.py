from __future__ import annotations

from pathlib import Path
import time

import torch

from mario_ai.dqn import append_stacked_state, initial_stacked_state, state_tensor
from mario_ai.env import MarioEnv
from mario_ai.features import observation_size
from mario_ai.fitness import exam_fitness
from mario_ai.models import DuelingMLPPolicy, MLPPolicy, load_genome


def load_checkpoint(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def model_from_checkpoint(checkpoint, device: torch.device) -> tuple[MLPPolicy, object, object, int]:
    env_cfg = checkpoint["env_config"]
    tile_cfg = checkpoint["tile_config"]
    action_count = int(checkpoint["action_count"])
    frame_stack = int(checkpoint.get("frame_stack", 1))
    hidden_size = int(checkpoint.get("hidden_size") or 64)
    input_size = observation_size(tile_cfg) * frame_stack
    if checkpoint.get("dueling"):
        model = DuelingMLPPolicy(input_size, action_count, hidden_size).to(device)
    else:
        model = MLPPolicy(input_size, action_count, hidden_size).to(device)

    if checkpoint["algorithm"] == "ga":
        load_genome(model, checkpoint["genome"].to(device))
    elif checkpoint["algorithm"] == "dqn":
        model.load_state_dict(checkpoint["policy_state_dict"])
    else:
        raise ValueError(f"Unknown algorithm in checkpoint: {checkpoint.get('algorithm')}")

    model.eval()
    return model, env_cfg, tile_cfg, frame_stack


def replay_checkpoint(path: Path, device: torch.device, seed: int = 123, delay: float = 0.01) -> None:
    checkpoint = load_checkpoint(path, device)
    if checkpoint.get("algorithm") == "ga" and checkpoint.get("genome_type") == "action_sequence":
        result = play_action_sequence(checkpoint["genome"], checkpoint["env_config"], seed, render=True, delay=delay)
        print(
            f"Replay finished | fitness {result.fitness:.1f} | x {result.x_pos} | "
            f"frames {result.frames} | win {result.did_win}"
        )
        return

    model, env_cfg, tile_cfg, frame_stack = model_from_checkpoint(checkpoint, device)
    result = play_loaded_model(model, env_cfg, tile_cfg, frame_stack, device, seed, render=True, delay=delay)
    print(
        f"Replay finished | fitness {result.fitness:.1f} | x {result.x_pos} | "
        f"frames {result.frames} | win {result.did_win}"
    )


class ReplayResult:
    def __init__(self, fitness: float, x_pos: int, frames: int, did_win: bool):
        self.fitness = fitness
        self.x_pos = x_pos
        self.frames = frames
        self.did_win = did_win


def play_action_sequence(
    actions,
    env_cfg,
    seed: int,
    render: bool = False,
    delay: float = 0.0,
    writer=None,
) -> ReplayResult:
    env = MarioEnv(env_cfg.world, env_cfg.stage, env_cfg.action_set)
    obs, _ = env.reset(seed=seed)
    best_x = 0
    last_progress_frame = 0
    done = False
    did_win = False
    frame = 0

    if writer is not None:
        writer.append_data(obs)

    for action in actions:
        if frame >= env_cfg.max_steps:
            break
        if render:
            env.render()
            if delay:
                time.sleep(delay)

        for _ in range(max(1, env_cfg.action_repeat)):
            obs, _, done, info = env.step(int(action))
            if writer is not None:
                writer.append_data(obs)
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
    return ReplayResult(exam_fitness(best_x, frame, did_win), best_x, frame, did_win)


def play_loaded_model(
    model: MLPPolicy,
    env_cfg,
    tile_cfg,
    frame_stack: int,
    device: torch.device,
    seed: int,
    render: bool = False,
    delay: float = 0.0,
    writer=None,
) -> ReplayResult:
    env = MarioEnv(env_cfg.world, env_cfg.stage, env_cfg.action_set)
    obs, info = env.reset(seed=seed)
    state = initial_stacked_state(obs, info, tile_cfg, frame_stack, env.ram)
    best_x = 0
    last_progress_frame = 0
    done = False
    did_win = False
    frame = 0

    if writer is not None:
        writer.append_data(obs)

    with torch.no_grad():
        while frame < env_cfg.max_steps:
            if render:
                env.render()
                if delay:
                    time.sleep(delay)

            action = int(model(state_tensor(state, device)).argmax(dim=1).item())

            for _ in range(max(1, env_cfg.action_repeat)):
                obs, _, done, info = env.step(action)
                if writer is not None:
                    writer.append_data(obs)
                frame += 1
                x_pos = int(info.get("x_pos", 0))
                did_win = bool(info.get("flag_get", False))
                if x_pos > best_x:
                    best_x = x_pos
                    last_progress_frame = frame
                if done or did_win or frame >= env_cfg.max_steps:
                    break

            state = append_stacked_state(state, obs, info, tile_cfg, frame_stack, env.ram)
            if done or did_win or frame - last_progress_frame >= env_cfg.stall_limit:
                break

    env.close()
    return ReplayResult(exam_fitness(best_x, frame, did_win), best_x, frame, did_win)


def export_replay_video(
    checkpoint_path: Path,
    output_path: Path,
    device: torch.device,
    seed: int = 123,
    fps: int = 60,
    render: bool = False,
    delay: float = 0.0,
) -> None:
    try:
        import imageio
    except ModuleNotFoundError as error:
        raise RuntimeError("Video export needs imageio. Install dependencies with: pip install -r requirements.txt") from error

    checkpoint = load_checkpoint(checkpoint_path, device)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with imageio.get_writer(output_path, fps=fps) as writer:
        if checkpoint.get("algorithm") == "ga" and checkpoint.get("genome_type") == "action_sequence":
            result = play_action_sequence(checkpoint["genome"], checkpoint["env_config"], seed, render, delay, writer)
        else:
            model, env_cfg, tile_cfg, frame_stack = model_from_checkpoint(checkpoint, device)
            result = play_loaded_model(model, env_cfg, tile_cfg, frame_stack, device, seed, render, delay, writer)
    print(
        f"Exported video to {output_path} | fitness {result.fitness:.1f} | "
        f"x {result.x_pos} | frames {result.frames} | win {result.did_win}"
    )
