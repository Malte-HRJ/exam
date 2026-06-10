from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mario_ai.config import DQNConfig, EnvConfig, TileConfig
from mario_ai.dqn import train_dqn
from mario_ai.train_utils import choose_device


def parse_args():
    parser = argparse.ArgumentParser(description="Train Mario with DQN.")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--observation", choices=["tiles", "state"], default="state")
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--stall-limit", type=int, default=1200)
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-starts", type=int, default=1000)
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--updates-per-train-step", type=int, default=1)
    parser.add_argument("--target-update-every", type=int, default=500)
    parser.add_argument("--replay-size", type=int, default=100_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-reward-squash", action="store_true")
    parser.add_argument("--milestone-interval", type=int, default=250)
    parser.add_argument("--milestone-bonus", type=float, default=10.0)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--epsilon-decay-steps", type=int, default=200_000)
    parser.add_argument("--plot-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/best_dqn.pt"))
    parser.add_argument("--history-csv", type=Path, default=Path("runs/dqn_history.csv"))
    parser.add_argument("--plot", type=Path, default=Path("runs/dqn_training.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    env_cfg = EnvConfig(args.world, args.stage, "simple", args.seed, args.max_steps, args.stall_limit, args.action_repeat)
    tile_cfg = TileConfig(observation_mode=args.observation)
    dqn_cfg = DQNConfig(
        episodes=args.episodes,
        frame_stack=args.frame_stack,
        hidden_size=args.hidden_size,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        batch_size=args.batch_size,
        replay_size=args.replay_size,
        learning_starts=args.learning_starts,
        train_every=args.train_every,
        updates_per_train_step=args.updates_per_train_step,
        target_update_every=args.target_update_every,
        grad_clip=args.grad_clip,
        squash_rewards=not args.no_reward_squash,
        milestone_interval=args.milestone_interval,
        milestone_bonus=args.milestone_bonus,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay_steps,
        checkpoint=args.checkpoint,
        history_csv=args.history_csv,
        plot_path=args.plot,
        plot_every=args.plot_every,
    )
    print(f"Device: {device}")
    train_dqn(env_cfg, tile_cfg, dqn_cfg, device)


if __name__ == "__main__":
    main()
