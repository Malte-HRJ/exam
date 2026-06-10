from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mario_ai.config import EnvConfig, GAConfig, TileConfig
from mario_ai.train_utils import choose_device
from mario_ai.ga import train_ga


def parse_args():
    parser = argparse.ArgumentParser(description="Train Mario with a genetic algorithm.")
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--workers", type=int, default=1, help="Parallel emulator workers for GA evaluation.")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--genome-length", type=int, default=0, help="Number of action genes. Defaults to max_steps / action_repeat.")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--stall-limit", type=int, default=350)
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--mutation-rate", type=float, default=0.05)
    parser.add_argument("--random-fraction", type=float, default=0.15)
    parser.add_argument("--stagnation-patience", type=int, default=12)
    parser.add_argument("--adaptive-boost", type=float, default=1.8)
    parser.add_argument("--max-mutation-rate", type=float, default=0.2)
    parser.add_argument("--plot-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/best_ga.pt"))
    parser.add_argument("--history-csv", type=Path, default=Path("runs/ga_history.csv"))
    parser.add_argument("--plot", type=Path, default=Path("runs/ga_training.png"))
    parser.add_argument("--resume", type=Path, default=None, help="Resume GA training from a checkpoint.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    env_cfg = EnvConfig(args.world, args.stage, "simple", args.seed, args.max_steps, args.stall_limit, args.action_repeat)
    tile_cfg = TileConfig()
    ga_cfg = GAConfig(
        population=args.population,
        generations=args.generations,
        genome_length=args.genome_length,
        workers=args.workers,
        mutation_rate=args.mutation_rate,
        random_fraction=args.random_fraction,
        stagnation_patience=args.stagnation_patience,
        adaptive_boost=args.adaptive_boost,
        max_mutation_rate=args.max_mutation_rate,
        checkpoint=args.checkpoint,
        history_csv=args.history_csv,
        plot_path=args.plot,
        plot_every=args.plot_every,
        resume=args.resume,
    )
    print(f"Device: {device}")
    train_ga(env_cfg, tile_cfg, ga_cfg, device)


if __name__ == "__main__":
    main()
