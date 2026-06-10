# Super Mario Bros GA vs DQN

Small, readable trainers for comparing a genetic algorithm and DQN on
`gym_super_mario_bros` / `nes_py`.

The genetic algorithm evolves a direct action sequence: each gene is an action
id from the selected Mario action set. DQN learns a policy from observations,
using either 16x16 screen tiles or structured emulator-state features.

## Setup

Python 3.10 or 3.11 is recommended for these older Gym/NES packages.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train GA

Start with a tiny smoke run:

```bash
python scripts/train_ga.py --population 4 --generations 1 --max-steps 50 --stall-limit 30
```

Longer run:

```bash
python scripts/train_ga.py --population 32 --generations 100 --max-steps 3000
```

Use several CPU workers for faster GA generations:

```bash
python scripts/train_ga.py --population 32 --generations 100 --max-steps 3000 --workers 4
```

The best genome is saved to `runs/best_ga.pt`, history to
`runs/ga_history.csv`, and the plot to `runs/ga_training.png`.

GA genomes are action DNA. With `simple` actions, each gene is a byte from
`0` to `6`, where `0` is `NOOP`. The default genome length is
`max_steps / action_repeat`, so one gene controls one repeated action.

## Train DQN

Start with:

```bash
python scripts/train_dqn.py --episodes 5 --max-steps 100 --learning-starts 50
```

Longer run:

```bash
python scripts/train_dqn.py --episodes 2000 \
  --action-repeat 6 \
  --hidden-size 128 \
  --batch-size 128 \
  --target-update-every 100 \
  --updates-per-train-step 2 \
  --milestone-interval 250 \
  --milestone-bonus 10 \
  --checkpoint runs/dqn_state_simple_milestones_v1.pt \
  --history-csv runs/dqn_state_simple_milestones_v1.csv \
  --plot runs/dqn_state_simple_milestones_v1.png
```

The best policy is saved to `runs/best_dqn.pt`, history to
`runs/dqn_history.csv`, and the plot to `runs/dqn_training.png`.

## Speed Tips

The NES emulator is the slowest part of training. The most useful knobs are:

- Both algorithms use the standard `simple` action set.
- Increase `--action-repeat` to make one decision cover more emulator frames.
- Lower `--max-steps` and `--stall-limit` while testing ideas.
- For GA, use `--workers 4` or another number that fits your CPU.
- Increase `--plot-every` if plotting gets annoying on very short runs.

Example faster GA run:

```bash
python scripts/train_ga.py --population 32 --generations 100 --workers 4 --action-repeat 6 --max-steps 2500 --stall-limit 250
```

GA workers keep their emulator instances alive across evaluations, so the first
generation is often slower than later generations. For action-DNA GA, the
biggest speed knobs are `--workers`, `--action-repeat`, `--max-steps`,
`--stall-limit`, and `--genome-length`.

Example faster DQN run:

```bash
python scripts/train_dqn.py --episodes 1000 --action-repeat 6 --max-steps 2500 --stall-limit 250
```

For DQN, the default is structured emulator-state observations because they are
much easier for a small DQN to learn from than averaged grayscale tiles:

```bash
python scripts/train_dqn.py --observation state --episodes 1000 --frame-stack 2
```

State observations are faster to extract than image tiles. They include named
features such as Mario position, speed, timer, win/death flags, nearby enemy
positions, and nearby level tile values from the emulator memory.

If DQN flattens early, try keeping exploration alive longer without adding
extra algorithmic overhead:

```bash
python scripts/train_dqn.py --episodes 2000 --epsilon-decay-steps 300000 --frame-stack 4 --action-repeat 4
```

## Plateau Fixes

GA uses two scores internally:

- Exam fitness is still the final comparison metric and checkpoint score.
- Selection fitness ignores time for non-winning agents. This helps agents
  learn to get farther before being optimized for speed after they can finish.

If GA stops improving, mutation now automatically increases after several stale
generations and the population keeps a small fraction of random new genomes.
That preserves exploration instead of only mutating the same local strategy.

DQN saves checkpoints from periodic greedy evaluation, not from lucky exploratory
episodes. It also stacks recent observations with `--frame-stack`, which lets
the model infer movement and jump timing from either tile or state input.

## Replay

```bash
python scripts/replay.py runs/best_ga.pt
python scripts/replay.py runs/best_dqn.pt
```

Use `--delay 0.02` if the emulator renders too quickly.

Export a replay video instead of opening the emulator window:

```bash
python scripts/replay.py runs/best_ga.pt --video runs/best_ga_replay.mp4
python scripts/replay.py runs/best_dqn.pt --video runs/best_dqn_replay.mp4 --fps 60
```

## Fitness

The GA uses the requested exam fitness formula from `mario_ai/fitness.py`:

```text
distance_bonus = distance ** 1.8
time_penalty = frames ** 1.5
early_progress_bonus = min(max(distance - 50, 0), 1) * 2500
win_bonus = did_win * 1_000_000
fitness = max(distance_bonus - time_penalty + early_progress_bonus + win_bonus, 1e-5)
```

DQN learns from a denser completion reward, but it only rewards rightward
progress, finishing the level, and avoiding wasted time. Coins and score are not
used. Each finished DQN episode is still scored with the same exam fitness, so
GA and DQN share one comparison metric.

## Project Layout

- `mario_ai/env.py`: Mario environment wrapper and compatibility patches.
- `mario_ai/features.py`: 16x16 block conversion and Mario-centered crop.
- `mario_ai/fitness.py`: exam fitness formula and DQN reward shaping.
- `mario_ai/models.py`: small MLP policy used by DQN.
- `mario_ai/ga.py`: genetic algorithm trainer that evolves action sequences.
- `mario_ai/dqn.py`: DQN trainer with replay buffer.
- `mario_ai/replay.py`: load and replay saved GA or DQN checkpoints.
- `mario_ai/plotting.py`: CSV and Matplotlib plots, updated every 10 iterations by default.
