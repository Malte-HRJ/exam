from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mario_ai.replay import export_replay_video, replay_checkpoint
from mario_ai.train_utils import choose_device


def parse_args():
    parser = argparse.ArgumentParser(description="Replay a saved Mario GA or DQN checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--delay", type=float, default=0.01)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--video", type=Path, help="Export the replay to a video file instead of opening a render window.")
    parser.add_argument("--fps", type=int, default=60, help="Frames per second for --video exports.")
    parser.add_argument("--render-while-exporting", action="store_true", help="Also show the emulator window while exporting video.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    if args.video:
        export_replay_video(
            args.checkpoint,
            args.video,
            device,
            seed=args.seed,
            fps=args.fps,
            render=args.render_while_exporting,
            delay=args.delay,
        )
    else:
        replay_checkpoint(args.checkpoint, device, args.seed, args.delay)


if __name__ == "__main__":
    main()
