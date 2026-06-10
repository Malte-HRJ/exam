from __future__ import annotations

import numpy as np

from mario_ai.config import TileConfig


PLAYER_FEATURES = 12
ENEMY_SLOTS = 5
ENEMY_FEATURES = 4


def observation_size(cfg: TileConfig) -> int:
    mode = getattr(cfg, "observation_mode", "tiles")
    if mode == "state":
        return PLAYER_FEATURES + ENEMY_SLOTS * ENEMY_FEATURES + cfg.size
    if mode != "tiles":
        raise ValueError(f"Unknown observation mode {mode!r}. Choose 'tiles' or 'state'.")
    return cfg.size


def signed_byte(value: int) -> int:
    return value - 256 if value > 127 else value


def screen_to_blocks(obs: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Convert a 240x256 RGB screen into mean grayscale 16x16 blocks."""

    height = (obs.shape[0] // block_size) * block_size
    width = (obs.shape[1] // block_size) * block_size
    cropped = obs[:height, :width].astype(np.float32)
    gray = cropped.mean(axis=2) / 255.0
    blocks = gray.reshape(height // block_size, block_size, width // block_size, block_size)
    return blocks.mean(axis=(1, 3))


def mario_block(info: dict, cfg: TileConfig) -> tuple[int, int]:
    """Estimate Mario's block on screen.

    The emulator reports reliable horizontal progress, but the exact on-screen
    player column is not part of Gym's public API. In side-scrolling Mario, the
    player is usually held around column 3, so that is the stable default.
    """

    row = cfg.default_mario_screen_row
    if "y_pos" in info:
        row = int(np.clip(int(info["y_pos"]) // cfg.block_size, 0, 14))
    return row, cfg.default_mario_screen_col


def tile_window(obs: np.ndarray, info: dict, cfg: TileConfig) -> np.ndarray:
    mario_row, mario_col = mario_block(info, cfg)
    top = mario_row - cfg.rows_above
    left = mario_col - cfg.cols_behind

    pixel_top = top * cfg.block_size
    pixel_left = left * cfg.block_size
    pixel_height = cfg.rows * cfg.block_size
    pixel_width = cfg.cols * cfg.block_size

    padded = np.zeros((pixel_height, pixel_width, 3), dtype=np.uint8)
    src_top = max(0, pixel_top)
    src_bottom = min(obs.shape[0], pixel_top + pixel_height)
    src_left = max(0, pixel_left)
    src_right = min(obs.shape[1], pixel_left + pixel_width)

    dst_top = src_top - pixel_top
    dst_left = src_left - pixel_left
    padded[
        dst_top : dst_top + (src_bottom - src_top),
        dst_left : dst_left + (src_right - src_left),
    ] = obs[src_top:src_bottom, src_left:src_right]

    gray = padded.astype(np.float32).mean(axis=2) / 255.0
    blocks = gray.reshape(cfg.rows, cfg.block_size, cfg.cols, cfg.block_size)
    return blocks.mean(axis=(1, 3))


def local_tile_state(info: dict, ram: np.ndarray, cfg: TileConfig) -> np.ndarray:
    tile_memory = ram[0x0500:0x06A0].astype(np.float32).reshape(13, 32)
    mario_row, mario_col = mario_block(info, cfg)
    top = mario_row - cfg.rows_above
    left = mario_col - cfg.cols_behind

    window = np.zeros((cfg.rows, cfg.cols), dtype=np.float32)
    for row in range(cfg.rows):
        src_row = top + row
        if src_row < 0 or src_row >= tile_memory.shape[0]:
            continue
        for col in range(cfg.cols):
            src_col = (left + col) % tile_memory.shape[1]
            window[row, col] = tile_memory[src_row, src_col] / 255.0
    return window.reshape(-1)


def state_observation_vector(info: dict, ram: np.ndarray, cfg: TileConfig) -> np.ndarray:
    x_pos = float(info.get("x_pos", 0))
    y_pos = float(info.get("y_pos", int(ram[0x03B8])))
    screen_x = float(ram[0x03AD]) / 255.0
    screen_y = float(ram[0x03B8]) / 255.0
    x_speed = signed_byte(int(ram[0x0057])) / 128.0
    y_speed = signed_byte(int(ram[0x009F])) / 128.0
    player_state = float(ram[0x000E]) / 11.0
    powerup_state = float(ram[0x0756]) / 3.0
    game_time = float(info.get("time", 0)) / 400.0
    life = float(ram[0x075A]) / 3.0
    did_win = 1.0 if info.get("flag_get", False) else 0.0
    is_dead = 1.0 if int(ram[0x000E]) in {0x06, 0x0B} else 0.0

    player = np.asarray(
        [
            min(x_pos / 4096.0, 1.0),
            y_pos / 255.0,
            screen_x,
            screen_y,
            x_speed,
            y_speed,
            player_state,
            powerup_state,
            game_time,
            life,
            did_win,
            is_dead,
        ],
        dtype=np.float32,
    )

    enemies = []
    for slot in range(ENEMY_SLOTS):
        active = 1.0 if int(ram[0x000F + slot]) else 0.0
        enemy_x = int(ram[0x006E + slot]) * 256 + int(ram[0x0087 + slot])
        enemy_y = int(ram[0x00CF + slot])
        relative_x = np.clip((enemy_x - x_pos) / 512.0, -1.0, 1.0)
        relative_y = np.clip((enemy_y - y_pos) / 240.0, -1.0, 1.0)
        enemy_type = float(ram[0x0016 + slot]) / 255.0
        enemies.extend([active, relative_x, relative_y, enemy_type])

    tiles = local_tile_state(info, ram, cfg)
    return np.concatenate([player, np.asarray(enemies, dtype=np.float32), tiles]).astype(np.float32)


def observation_vector(obs: np.ndarray, info: dict, cfg: TileConfig, ram: np.ndarray | None = None) -> np.ndarray:
    mode = getattr(cfg, "observation_mode", "tiles")
    if mode == "state":
        if ram is None:
            raise ValueError("State observation mode needs the emulator RAM array.")
        return state_observation_vector(info, ram, cfg)
    if mode != "tiles":
        raise ValueError(f"Unknown observation mode {mode!r}. Choose 'tiles' or 'state'.")
    return tile_window(obs, info, cfg).reshape(-1).astype(np.float32)
