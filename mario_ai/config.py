from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class EnvConfig:
    world: int = 1
    stage: int = 1
    action_set: str = "simple"
    seed: int = 42
    max_steps: int = 3000
    stall_limit: int = 350
    action_repeat: int = 4


@dataclass
class TileConfig:
    observation_mode: str = "tiles"
    block_size: int = 16
    rows_above: int = 5
    rows_below: int = 2
    cols_behind: int = 1
    cols_ahead: int = 6
    default_mario_screen_col: int = 3
    default_mario_screen_row: int = 12

    @property
    def rows(self) -> int:
        return self.rows_above + 1 + self.rows_below

    @property
    def cols(self) -> int:
        return self.cols_behind + 1 + self.cols_ahead

    @property
    def size(self) -> int:
        return self.rows * self.cols


@dataclass
class GAConfig:
    population: int = 24
    generations: int = 30
    genome_length: int = 0
    workers: int = 1
    elite_fraction: float = 0.2
    mutation_rate: float = 0.05
    random_fraction: float = 0.15
    stagnation_patience: int = 12
    adaptive_boost: float = 1.8
    max_mutation_rate: float = 0.2
    tournament_size: int = 4
    checkpoint: Path = Path("runs/best_ga.pt")
    history_csv: Path = Path("runs/ga_history.csv")
    plot_path: Path = Path("runs/ga_training.png")
    plot_every: int = 10
    resume: Path | None = None


@dataclass
class DQNConfig:
    episodes: int = 500
    frame_stack: int = 4
    hidden_size: int = 64
    eval_every: int = 25
    eval_episodes: int = 1
    learning_rate: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 64
    replay_size: int = 50_000
    learning_starts: int = 1_000
    train_every: int = 4
    updates_per_train_step: int = 1
    target_update_every: int = 500
    grad_clip: float = 1.0
    squash_rewards: bool = True
    milestone_interval: int = 250
    milestone_bonus: float = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.02
    epsilon_decay_steps: int = 200_000
    checkpoint: Path = Path("runs/best_dqn.pt")
    history_csv: Path = Path("runs/dqn_history.csv")
    plot_path: Path = Path("runs/dqn_training.png")
    plot_every: int = 10
