from __future__ import annotations

import contextlib
import io
import os
import warnings

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="gym")

if not hasattr(np, "bool8"):
    np.bool8 = np.bool_

with contextlib.redirect_stderr(io.StringIO()):
    import gym
    import gym_super_mario_bros
    import gym_super_mario_bros.smb_env
    import nes_py._rom
    from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
    from nes_py.wrappers import JoypadSpace

gym.logger.set_level(40)


ACTION_SETS = {
    "simple": SIMPLE_MOVEMENT,
}


def patch_legacy_mario_stack() -> None:
    """Keep old gym_super_mario_bros/nes_py code working on modern NumPy."""

    rom_class = nes_py._rom.ROM
    rom_class.prg_rom_size = property(lambda self: 16 * int(self.header[4]))
    rom_class.chr_rom_size = property(lambda self: 8 * int(self.header[5]))

    smb_class = gym_super_mario_bros.smb_env.SuperMarioBrosEnv
    smb_class._level = property(lambda self: int(self.ram[0x075F]) * 4 + int(self.ram[0x075C]))
    smb_class._world = property(lambda self: int(self.ram[0x075F]) + 1)
    smb_class._stage = property(lambda self: int(self.ram[0x075C]) + 1)
    smb_class._area = property(lambda self: int(self.ram[0x0760]) + 1)
    smb_class._life = property(lambda self: int(self.ram[0x075A]))
    smb_class._x_position = property(lambda self: int(self.ram[0x006D]) * 0x100 + int(self.ram[0x0086]))
    smb_class._left_x_position = property(lambda self: (int(self.ram[0x0086]) - int(self.ram[0x071C])) % 256)
    smb_class._y_pixel = property(lambda self: int(self.ram[0x03B8]))
    smb_class._y_viewport = property(lambda self: int(self.ram[0x00B5]))
    smb_class._player_state = property(lambda self: int(self.ram[0x000E]))


patch_legacy_mario_stack()


class MarioEnv:
    def __init__(self, world: int = 1, stage: int = 1, action_set: str = "simple"):
        if action_set not in ACTION_SETS:
            raise ValueError(f"Unknown action set {action_set!r}. Choose one of {sorted(ACTION_SETS)}.")
        env_id = f"SuperMarioBros-{world}-{stage}-v0"
        self.env = JoypadSpace(gym_super_mario_bros.make(env_id), ACTION_SETS[action_set])

    @property
    def action_count(self) -> int:
        return self.env.action_space.n

    @property
    def ram(self) -> np.ndarray:
        try:
            return np.asarray(self.env.unwrapped.ram, dtype=np.uint8)
        except AttributeError:
            return np.asarray(self.env.env.ram, dtype=np.uint8)

    def reset(self, seed: int | None = None):
        try:
            result = self.env.reset(seed=seed)
        except TypeError:
            result = self.env.reset()
        obs = result[0] if isinstance(result, tuple) else result
        return obs, {}

    def step(self, action: int):
        result = self.env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            return obs, float(reward), bool(terminated or truncated), info
        obs, reward, done, info = result
        return obs, float(reward), bool(done), info

    def render(self) -> None:
        self.env.render()

    def close(self) -> None:
        self.env.close()
