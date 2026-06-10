from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from mario_ai.config import EnvConfig, GAConfig, TileConfig
from mario_ai.env import MarioEnv
from mario_ai.plotting import append_record, save_plot
from mario_ai.rollout import RolloutResult, run_action_sequence, run_action_sequence_in_env


_WORKER_ENV: MarioEnv | None = None
_WORKER_ENV_KEY: tuple[int, int, str] | None = None


@dataclass
class GARecord:
    generation: int
    fitness: float
    best_fitness: float
    selection_fitness: float
    avg_fitness: float
    x_pos: int
    best_x: int
    frames: int
    wins: int
    selection_x: int
    checkpoint_x: int
    mutation_rate: float
    stagnant_generations: int


def random_genome(size: int, action_count: int) -> np.ndarray:
    return np.random.randint(0, action_count, size=size, dtype=np.uint8)


def mutate(genome: np.ndarray, rate: float, action_count: int) -> np.ndarray:
    child = genome.copy()
    mask = np.random.random(child.shape[0]) < rate
    child[mask] = np.random.randint(0, action_count, size=int(mask.sum()), dtype=np.uint8)
    return child


def crossover(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mask = np.random.random(a.shape[0]) < 0.5
    return np.where(mask, a, b).astype(np.uint8)


def training_fitness(result: RolloutResult, cfg: GAConfig) -> float:
    if result.did_win:
        return result.fitness

    return max(float(result.x_pos) ** 1.8, 10.0**-5)


def tournament_select(scored: list[tuple[float, RolloutResult, np.ndarray]], size: int) -> np.ndarray:
    contenders = random.sample(scored, k=min(size, len(scored)))
    return max(contenders, key=lambda item: item[0])[2]


def evaluate_genome(
    genome: np.ndarray,
    env_cfg: EnvConfig,
    seed: int,
    env: MarioEnv | None = None,
) -> RolloutResult:
    if env is None:
        return run_action_sequence(genome, env_cfg, seed)
    return run_action_sequence_in_env(env, genome, env_cfg, seed)


def evaluate_genome_worker(payload) -> tuple[int, RolloutResult]:
    global _WORKER_ENV, _WORKER_ENV_KEY
    index, genome, env_cfg, seed = payload
    torch.set_num_threads(1)
    env_key = (env_cfg.world, env_cfg.stage, env_cfg.action_set)
    if _WORKER_ENV is None or _WORKER_ENV_KEY != env_key:
        if _WORKER_ENV is not None:
            _WORKER_ENV.close()
        _WORKER_ENV = MarioEnv(env_cfg.world, env_cfg.stage, env_cfg.action_set)
        _WORKER_ENV_KEY = env_key
    result = evaluate_genome(genome, env_cfg, seed, _WORKER_ENV)
    return index, result


def save_ga_checkpoint(
    path,
    genome: np.ndarray,
    generation: int,
    result: RolloutResult,
    env_cfg: EnvConfig,
    action_count: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algorithm": "ga",
            "genome": genome.astype(np.uint8),
            "generation": generation,
            "fitness": result.fitness,
            "x_pos": result.x_pos,
            "frames": result.frames,
            "did_win": result.did_win,
            "env_config": env_cfg,
            "action_count": action_count,
            "genome_type": "action_sequence",
            "genome_length": int(len(genome)),
        },
        path,
    )


def train_ga(env_cfg: EnvConfig, tile_cfg: TileConfig, ga_cfg: GAConfig, device: torch.device) -> None:
    random.seed(env_cfg.seed)
    np.random.seed(env_cfg.seed)
    torch.manual_seed(env_cfg.seed)

    from mario_ai.env import ACTION_SETS

    action_count = len(ACTION_SETS[env_cfg.action_set])
    genome_length = ga_cfg.genome_length or max(1, int(np.ceil(env_cfg.max_steps / max(1, env_cfg.action_repeat))))
    population = [random_genome(genome_length, action_count) for _ in range(ga_cfg.population)]

    best_genome = population[0]
    best_result = RolloutResult(10.0**-5, 0, 0, False, False)
    best_x_seen = 0
    records: list[GARecord] = []
    if ga_cfg.history_csv.exists():
        ga_cfg.history_csv.unlink()
    started = time.time()
    worker_count = max(1, min(ga_cfg.workers, ga_cfg.population))
    executor = ProcessPoolExecutor(max_workers=worker_count) if worker_count > 1 else None
    local_env = MarioEnv(env_cfg.world, env_cfg.stage, env_cfg.action_set) if worker_count == 1 else None
    stagnant_generations = 0
    current_mutation_rate = ga_cfg.mutation_rate

    try:
        for generation in range(1, ga_cfg.generations + 1):
            if worker_count == 1:
                evaluated: list[tuple[RolloutResult, np.ndarray]] = []
                for index, genome in enumerate(population):
                    result = evaluate_genome(
                        genome,
                        env_cfg,
                        env_cfg.seed + generation * 1000 + index,
                        local_env,
                    )
                    evaluated.append((result, genome))
            else:
                payloads = [
                    (
                        index,
                        genome,
                        env_cfg,
                        env_cfg.seed + generation * 1000 + index,
                    )
                    for index, genome in enumerate(population)
                ]
                evaluated = []
                for index, result in executor.map(evaluate_genome_worker, payloads):
                    evaluated.append((result, population[index]))

            scored = [(training_fitness(result, ga_cfg), result, genome) for result, genome in evaluated]
            scored.sort(key=lambda item: item[0], reverse=True)
            generation_selection_fitness, generation_selection_best, _ = scored[0]
            generation_exam_best, generation_exam_best_genome = max(evaluated, key=lambda item: item[0].fitness)
            improved_checkpoint = False
            improved_distance = generation_exam_best.x_pos > best_x_seen
            best_x_seen = max(best_x_seen, generation_exam_best.x_pos)
            if generation_exam_best.fitness > best_result.fitness:
                best_result = generation_exam_best
                best_genome = generation_exam_best_genome.copy()
                improved_checkpoint = True
                save_ga_checkpoint(
                    ga_cfg.checkpoint,
                    best_genome,
                    generation,
                    best_result,
                    env_cfg,
                    action_count,
                )

            has_winning_checkpoint = best_result.did_win
            if (has_winning_checkpoint and improved_checkpoint) or (not has_winning_checkpoint and improved_distance):
                stagnant_generations = 0
                current_mutation_rate = ga_cfg.mutation_rate
            else:
                stagnant_generations += 1
                if stagnant_generations >= ga_cfg.stagnation_patience:
                    boost_level = 1 + (stagnant_generations - ga_cfg.stagnation_patience) // max(1, ga_cfg.stagnation_patience)
                    boost = ga_cfg.adaptive_boost ** boost_level
                    current_mutation_rate = min(ga_cfg.max_mutation_rate, ga_cfg.mutation_rate * boost)

            fitnesses = [result.fitness for _, result, _ in scored]
            wins = sum(1 for _, result, _ in scored if result.did_win)
            record = GARecord(
                generation=generation,
                fitness=generation_exam_best.fitness,
                best_fitness=best_result.fitness,
                selection_fitness=generation_selection_fitness,
                avg_fitness=float(np.mean(fitnesses)),
                x_pos=generation_exam_best.x_pos,
                best_x=best_x_seen,
                frames=generation_exam_best.frames,
                wins=wins,
                selection_x=generation_selection_best.x_pos,
                checkpoint_x=best_result.x_pos,
                mutation_rate=current_mutation_rate,
                stagnant_generations=stagnant_generations,
            )
            records.append(record)
            append_record(ga_cfg.history_csv, record)

            elapsed = time.time() - started
            print(
                f"GA generation {generation:03d}/{ga_cfg.generations} | "
                f"fitness {generation_exam_best.fitness:.1f} | best {best_result.fitness:.1f} | "
                f"x {generation_exam_best.x_pos} | best x {best_x_seen} | wins {wins} | "
                f"selection x {generation_selection_best.x_pos} | "
                f"mutation {current_mutation_rate:.3f} | "
                f"{'saved' if improved_checkpoint else f'stale {stagnant_generations}'} | "
                f"workers {worker_count} | {elapsed / generation:.1f}s/gen"
            )

            if generation % max(1, ga_cfg.plot_every) == 0 or generation == ga_cfg.generations:
                save_plot(ga_cfg.plot_path, records, "Mario GA training", "generation")

            elite_count = max(1, int(ga_cfg.population * ga_cfg.elite_fraction))
            random_count = max(0, int(ga_cfg.population * ga_cfg.random_fraction))
            next_population = [genome.copy() for _, _, genome in scored[:elite_count]]
            child_target = ga_cfg.population - random_count
            while len(next_population) < child_target:
                parent_a = tournament_select(scored, ga_cfg.tournament_size)
                parent_b = tournament_select(scored, ga_cfg.tournament_size)
                next_population.append(mutate(crossover(parent_a, parent_b), current_mutation_rate, action_count))
            while len(next_population) < ga_cfg.population:
                next_population.append(random_genome(genome_length, action_count))
            population = next_population
    finally:
        if local_env is not None:
            local_env.close()
        if executor is not None:
            executor.shutdown()

    save_ga_checkpoint(ga_cfg.checkpoint, best_genome, ga_cfg.generations, best_result, env_cfg, action_count)
    save_plot(ga_cfg.plot_path, records, "Mario GA training", "generation")
