from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from mario_ai.config import DQNConfig, EnvConfig, TileConfig
from mario_ai.env import ACTION_SETS, MarioEnv
from mario_ai.features import observation_size, observation_vector
from mario_ai.fitness import dqn_selection_score, exam_fitness, shaped_dqn_reward
from mario_ai.models import MLPPolicy
from mario_ai.plotting import append_record, save_plot


@dataclass
class DQNRecord:
    episode: int
    fitness: float
    selection_score: float
    best_fitness: float
    best_score: float
    x_pos: int
    best_x: int
    frames: int
    reward: float
    loss: float
    updates: int
    epsilon: float
    eval_fitness: float
    eval_score: float
    eval_x: float
    eval_frames: float
    did_win: bool


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action: int, reward: float, next_state, done: bool) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int, device: torch.device):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return (
            torch.as_tensor(np.stack(states), dtype=torch.float32, device=device),
            torch.as_tensor(actions, dtype=torch.long, device=device).unsqueeze(1),
            torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.as_tensor(np.stack(next_states), dtype=torch.float32, device=device),
            torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.buffer)


def epsilon_by_step(step: int, cfg: DQNConfig) -> float:
    fraction = min(1.0, step / max(1, cfg.epsilon_decay_steps))
    return cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)


def squash_reward(reward: float) -> float:
    return float(np.sign(reward) * (np.sqrt(abs(reward) + 1.0) - 1.0) + 0.001 * reward)


def state_tensor(state: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(state[None], dtype=torch.float32, device=device)


def optimize(policy, target, optimizer, replay: ReplayBuffer, cfg: DQNConfig, device: torch.device):
    if len(replay) < cfg.learning_starts or len(replay) < cfg.batch_size:
        return None

    states, actions, rewards, next_states, dones = replay.sample(cfg.batch_size, device)
    q_values = policy(states).gather(1, actions)
    with torch.no_grad():
        next_actions = policy(next_states).argmax(dim=1, keepdim=True)
        next_q_values = target(next_states).gather(1, next_actions)
        targets = rewards + cfg.gamma * (1.0 - dones) * next_q_values

    loss = F.smooth_l1_loss(q_values, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
    optimizer.step()
    return float(loss.item())


def bias_policy_toward_running(policy: MLPPolicy, action_count: int) -> None:
    if action_count != 7:
        return
    bias = torch.zeros(action_count)
    bias[4] = 0.25  # right + A + B
    bias[3] = 0.15  # right + B
    bias[2] = 0.10  # right + A
    bias[1] = 0.05  # right
    policy.set_action_bias(bias)


def random_exploration_action(action_count: int) -> int:
    if action_count == 7:
        return random.choices(range(action_count), weights=[0.02, 0.10, 0.20, 0.25, 0.35, 0.06, 0.02], k=1)[0]
    return random.randrange(action_count)


def initial_stacked_state(obs, info: dict, tile_cfg: TileConfig, frame_stack: int, ram=None) -> np.ndarray:
    frame = observation_vector(obs, info, tile_cfg, ram)
    return np.tile(frame, max(1, frame_stack)).astype(np.float32)


def append_stacked_state(state: np.ndarray, obs, info: dict, tile_cfg: TileConfig, frame_stack: int, ram=None) -> np.ndarray:
    frame_stack = max(1, frame_stack)
    frame = observation_vector(obs, info, tile_cfg, ram)
    if frame_stack == 1:
        return frame
    frame_size = observation_size(tile_cfg)
    return np.concatenate([state[frame_size:], frame]).astype(np.float32)


def save_dqn_checkpoint(path, policy, target, optimizer, record: DQNRecord, env_cfg, tile_cfg, total_steps, action_count):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algorithm": "dqn",
            "policy_state_dict": policy.state_dict(),
            "target_state_dict": target.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "record": record,
            "total_steps": total_steps,
            "env_config": env_cfg,
            "tile_config": tile_cfg,
            "action_count": action_count,
            "frame_stack": policy.input_size // observation_size(tile_cfg),
            "hidden_size": policy.hidden_size,
            "model_type": "mlp",
            "dueling": False,
        },
        path,
    )


def checkpoint_key(did_win: bool, x_pos: int, frames: int) -> tuple[int, int, int]:
    return int(did_win), int(x_pos), -int(frames)


def evaluate_policy(policy, env_cfg: EnvConfig, tile_cfg: TileConfig, cfg: DQNConfig, device: torch.device, seed: int):
    fitnesses = []
    best_key = (-1, -1, -10**9)
    best_run = {
        "fitness": 10.0**-5,
        "score": 10.0**-5,
        "x_pos": 0,
        "frames": env_cfg.max_steps,
        "did_win": False,
    }
    policy.eval()
    env = MarioEnv(env_cfg.world, env_cfg.stage, env_cfg.action_set)
    try:
        with torch.no_grad():
            for run in range(max(1, cfg.eval_episodes)):
                obs, info = env.reset(seed=seed + run)
                state = initial_stacked_state(obs, info, tile_cfg, cfg.frame_stack, env.ram)
                best_x = 0
                last_progress_frame = 0
                done = False
                did_win = False
                frames = 0

                while frames < env_cfg.max_steps:
                    action = int(policy(state_tensor(state, device)).argmax(dim=1).item())
                    for _ in range(max(1, env_cfg.action_repeat)):
                        obs, _, done, info = env.step(action)
                        frames += 1
                        x_pos = int(info.get("x_pos", 0))
                        did_win = bool(info.get("flag_get", False))
                        if x_pos > best_x:
                            best_x = x_pos
                            last_progress_frame = frames
                        if done or did_win or frames >= env_cfg.max_steps:
                            break

                    state = append_stacked_state(state, obs, info, tile_cfg, cfg.frame_stack, env.ram)
                    if done or did_win or frames - last_progress_frame >= env_cfg.stall_limit:
                        break

                fitness = exam_fitness(best_x, frames, did_win)
                score = dqn_selection_score(best_x, frames, did_win)
                key = checkpoint_key(did_win, best_x, frames)
                fitnesses.append(fitness)
                if key > best_key:
                    best_key = key
                    best_run = {
                        "fitness": fitness,
                        "score": score,
                        "x_pos": best_x,
                        "frames": frames,
                        "did_win": did_win,
                    }
    finally:
        env.close()

    policy.train()
    return float(np.mean(fitnesses)), best_run["score"], best_run["x_pos"], best_run["frames"], best_run["did_win"], best_key


def train_dqn(env_cfg: EnvConfig, tile_cfg: TileConfig, dqn_cfg: DQNConfig, device: torch.device) -> None:
    random.seed(env_cfg.seed)
    np.random.seed(env_cfg.seed)
    torch.manual_seed(env_cfg.seed)

    action_count = len(ACTION_SETS[env_cfg.action_set])
    input_size = observation_size(tile_cfg) * max(1, dqn_cfg.frame_stack)
    policy = MLPPolicy(input_size, action_count, dqn_cfg.hidden_size).to(device)
    target = MLPPolicy(input_size, action_count, dqn_cfg.hidden_size).to(device)
    bias_policy_toward_running(policy, action_count)
    target.load_state_dict(policy.state_dict())
    target.eval()

    optimizer = optim.Adam(policy.parameters(), lr=dqn_cfg.learning_rate)
    replay = ReplayBuffer(dqn_cfg.replay_size)

    best_eval_fitness = -float("inf")
    best_eval_score = -float("inf")
    best_eval_key = (-1, -1, -10**9)
    best_eval_x = 0
    total_steps = 0
    updates = 0
    next_train_step = dqn_cfg.learning_starts
    next_target_update_step = dqn_cfg.target_update_every
    records: list[DQNRecord] = []
    losses = deque(maxlen=100)
    if dqn_cfg.history_csv.exists():
        dqn_cfg.history_csv.unlink()

    env = MarioEnv(env_cfg.world, env_cfg.stage, env_cfg.action_set)
    try:
        for episode in range(1, dqn_cfg.episodes + 1):
            obs, info = env.reset(seed=env_cfg.seed + episode)
            state = initial_stacked_state(obs, info, tile_cfg, dqn_cfg.frame_stack, env.ram)
            episode_reward = 0.0
            best_episode_x = 0
            last_progress_frame = 0
            did_win = False
            done = False
            frames = 0
            next_milestone = max(1, dqn_cfg.milestone_interval)

            while frames < env_cfg.max_steps:
                epsilon = epsilon_by_step(total_steps, dqn_cfg)
                if random.random() < epsilon:
                    action = random_exploration_action(action_count)
                else:
                    with torch.no_grad():
                        q_values = policy(state_tensor(state, device))
                        action = int(q_values.argmax(dim=1).item())

                raw_reward_sum = 0.0
                previous_x = best_episode_x
                for _ in range(max(1, env_cfg.action_repeat)):
                    obs, raw_reward, done, info = env.step(action)
                    frames += 1
                    total_steps += 1
                    raw_reward_sum += raw_reward
                    x_pos = int(info.get("x_pos", 0))
                    did_win = bool(info.get("flag_get", False))
                    if x_pos > best_episode_x:
                        best_episode_x = x_pos
                        last_progress_frame = frames
                    if done or did_win or frames >= env_cfg.max_steps:
                        break

                stalled = frames - last_progress_frame >= env_cfg.stall_limit
                terminal = done or did_win or frames >= env_cfg.max_steps or stalled
                reward = shaped_dqn_reward(raw_reward_sum, info, previous_x, done)
                while dqn_cfg.milestone_bonus > 0 and best_episode_x >= next_milestone:
                    reward += dqn_cfg.milestone_bonus
                    next_milestone += max(1, dqn_cfg.milestone_interval)
                if stalled and not done and not did_win:
                    reward -= 1.0
                if dqn_cfg.squash_rewards:
                    reward = squash_reward(reward)

                next_state = append_stacked_state(state, obs, info, tile_cfg, dqn_cfg.frame_stack, env.ram)
                replay.push(state, action, reward, next_state, terminal)
                state = next_state
                episode_reward += reward

                while total_steps >= next_train_step:
                    for _ in range(max(1, dqn_cfg.updates_per_train_step)):
                        loss = optimize(policy, target, optimizer, replay, dqn_cfg, device)
                        if loss is not None:
                            losses.append(loss)
                            updates += 1
                    next_train_step += dqn_cfg.train_every

                while total_steps >= next_target_update_step:
                    target.load_state_dict(policy.state_dict())
                    next_target_update_step += dqn_cfg.target_update_every

                if terminal:
                    break

            fitness = exam_fitness(best_episode_x, frames, did_win)
            selection_score = dqn_selection_score(best_episode_x, frames, did_win)
            eval_fitness = float("nan")
            eval_score = float("nan")
            eval_x = float("nan")
            eval_frames = float("nan")
            improved_eval = False
            should_evaluate = episode == 1 or episode % max(1, dqn_cfg.eval_every) == 0 or did_win
            if should_evaluate:
                eval_fitness, eval_score, eval_x, eval_frames, eval_win, eval_key = evaluate_policy(
                    policy,
                    env_cfg,
                    tile_cfg,
                    dqn_cfg,
                    device,
                    env_cfg.seed + 100_000 + episode * 100,
                )
                if eval_key > best_eval_key:
                    best_eval_key = eval_key
                    best_eval_fitness = eval_fitness
                    best_eval_score = eval_score
                    best_eval_x = eval_x
                    improved_eval = True

            record = DQNRecord(
                episode=episode,
                fitness=fitness,
                selection_score=selection_score,
                best_fitness=best_eval_fitness,
                best_score=best_eval_score,
                x_pos=best_episode_x,
                best_x=best_eval_x,
                frames=frames,
                reward=episode_reward,
                loss=float(np.mean(losses)) if losses else 0.0,
                updates=updates,
                epsilon=epsilon_by_step(total_steps, dqn_cfg),
                eval_fitness=eval_fitness,
                eval_score=eval_score,
                eval_x=eval_x,
                eval_frames=eval_frames,
                did_win=did_win,
            )
            records.append(record)
            append_record(dqn_cfg.history_csv, record)

            if improved_eval:
                save_dqn_checkpoint(dqn_cfg.checkpoint, policy, target, optimizer, record, env_cfg, tile_cfg, total_steps, action_count)

            print(
                f"DQN episode {episode:04d}/{dqn_cfg.episodes} | fitness {fitness:.1f} | "
                f"score {selection_score:.1f} | best score {best_eval_score:.1f} | "
                f"x {best_episode_x} | best eval x {best_eval_x} | "
                f"reward {episode_reward:.1f} | eps {record.epsilon:.3f} | "
                f"loss {record.loss:.4f} | updates {updates}"
            )
            if should_evaluate:
                print(
                    f"Greedy eval | fitness {eval_fitness:.1f} | score {eval_score:.1f} | "
                    f"x {eval_x} | frames {eval_frames} | win {eval_win}"
                )

            if episode % max(1, dqn_cfg.plot_every) == 0 or episode == dqn_cfg.episodes:
                save_plot(dqn_cfg.plot_path, records, "Mario DQN training", "episode")
    finally:
        env.close()

    save_plot(dqn_cfg.plot_path, records, "Mario DQN training", "episode")
