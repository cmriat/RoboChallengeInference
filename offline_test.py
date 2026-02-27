#!/usr/bin/env python3
"""
Offline Test Script - 4-Frame Action Chunk Visualization

Visualize predicted action chunks against ground truth at 4 key frames.

Usage:
    pixi run python offline_test.py \
        --checkpoint /path/to/checkpoint \
        --data_dir /path/to/data \
        --episode 0 \
        --chunk_steps 30 \
        --output action_chunks.png
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

# Add Pi project path
PI_PROJECT_PATH = "/pfs/pfs-uaDOJM/home/maozan/code/Pi/src"
sys.path.insert(0, PI_PROJECT_PATH)

from demo import DummyPolicy, GPUClient

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'joint7', 'gripper']


class OfflineDataLoader:
    """Load training data from parquet files and video frames."""

    # Camera key mapping: model key -> video directory name
    CAMERA_VIDEO_MAP = {
        "main": "observation.images.main",
        "handeye": "observation.images.handeye",
        "side": "observation.images.side",
    }

    # Platform camera key mapping: platform key -> camera name
    PLATFORM_CAMERA_MAP = {
        "high": "side",
        "left_hand": "handeye",
        "right_hand": "main",
    }

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.info = self._load_info()
        self.episodes_meta = self._load_episodes_meta()
        self._video_captures: dict[str, cv2.VideoCapture] = {}

    def _load_info(self) -> dict:
        info_path = self.data_dir / "meta" / "info.json"
        with open(info_path, 'r') as f:
            return json.load(f)

    def _load_episodes_meta(self) -> list[dict]:
        episodes_path = self.data_dir / "meta" / "episodes.jsonl"
        episodes = []
        with open(episodes_path, 'r') as f:
            for line in f:
                if line.strip():
                    episodes.append(json.loads(line))
        return episodes

    def get_episode_count(self) -> int:
        return self.info.get("total_episodes", len(self.episodes_meta))

    def get_episode_length(self, episode_idx: int) -> int:
        return self.episodes_meta[episode_idx]["length"]

    def load_episode_data(self, episode_idx: int) -> pd.DataFrame:
        chunk_idx = episode_idx // self.info.get("chunks_size", 1000)
        parquet_path = self.data_dir / f"data/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.parquet"
        return pd.read_parquet(parquet_path)

    def _get_video_capture(self, episode_idx: int, camera_key: str) -> Optional[cv2.VideoCapture]:
        cache_key = f"{episode_idx}_{camera_key}"
        if cache_key not in self._video_captures:
            chunk_idx = episode_idx // self.info.get("chunks_size", 1000)
            video_dir = self.CAMERA_VIDEO_MAP.get(camera_key, camera_key)
            video_path = self.data_dir / f"videos/chunk-{chunk_idx:03d}/{video_dir}/episode_{episode_idx:06d}.mp4"

            if not video_path.exists():
                logger.warning(f"Video not found: {video_path}")
                return None

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                logger.warning(f"Failed to open video: {video_path}")
                return None

            self._video_captures[cache_key] = cap

        return self._video_captures.get(cache_key)

    def get_frame(self, episode_idx: int, frame_idx: int, camera_key: str) -> Optional[np.ndarray]:
        cap = self._get_video_capture(episode_idx, camera_key)
        if cap is None:
            return None

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            return None

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def get_state_dict(self, episode_idx: int, frame_idx: int, df: pd.DataFrame) -> dict:
        row = df.iloc[frame_idx]

        images = {}
        for platform_key, camera_key in self.PLATFORM_CAMERA_MAP.items():
            frame = self.get_frame(episode_idx, frame_idx, camera_key)
            if frame is not None:
                frame_resized = cv2.resize(frame, (224, 224))
                frame_bgr = cv2.cvtColor(frame_resized, cv2.COLOR_RGB2BGR)
                _, encoded = cv2.imencode('.png', frame_bgr)
                images[platform_key] = encoded.tobytes()
            else:
                images[platform_key] = None

        state = np.array(row['observation.state'], dtype=np.float32)

        return {
            'images': images,
            'action': state.tolist(),
            'state': 'normal',
            'pending_actions': 0,
            'timestamp': row.get('timestamp', 0),
        }

    def get_ground_truth_action(self, df: pd.DataFrame, frame_idx: int) -> np.ndarray:
        return np.array(df.iloc[frame_idx]['action'], dtype=np.float32)

    def close(self):
        for cap in self._video_captures.values():
            if cap is not None:
                cap.release()
        self._video_captures.clear()


def visualize_4frames_action_chunks(
    checkpoint_path: str,
    data_dir: str,
    episode_idx: int = 0,
    chunk_steps: int = 30,
    output_path: Optional[str] = None,
):
    """
    Visualize 4-frame action chunk comparison with ground truth.

    Creates a 4x8 grid showing action chunks at 4 key frames:
    - Row 0: First frame (frame 0)
    - Row 1: Middle frame 1 (episode_length // 3)
    - Row 2: Middle frame 2 (2 * episode_length // 3)
    - Row 3: Last frame (episode_length - chunk_steps)

    Each subplot shows:
    - Blue solid line: Ground Truth trajectory (chunk_steps)
    - Red dashed line: Predicted action chunk (chunk_steps)
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Auto-generate output path if not provided
    if output_path is None:
        output_path = f"action_chunks_4frames_episode{episode_idx}.png"
        logger.info(f"No output path specified, using default: {output_path}")

    logger.info("Loading model and data...")
    policy = DummyPolicy(checkpoint_path, num_actions_to_send=30)
    gpu_client = GPUClient(policy)
    data_loader = OfflineDataLoader(data_dir)

    episode_length = data_loader.get_episode_length(episode_idx)
    df = data_loader.load_episode_data(episode_idx)
    logger.info(f"Episode {episode_idx}: {episode_length} frames")

    # Determine 4 key frames
    if episode_length < chunk_steps * 2:
        logger.error(f"Episode too short: {episode_length} frames, need at least {chunk_steps * 2}")
        return

    frame_positions = [
        0,  # First frame
        episode_length // 3,  # Middle 1
        2 * episode_length // 3,  # Middle 2
        max(episode_length - chunk_steps, episode_length // 2),  # Last frame
    ]

    # Ensure last frame has enough data
    frame_positions[3] = min(frame_positions[3], episode_length - chunk_steps)

    logger.info(f"Selected frames: {frame_positions}")

    # Collect predictions for each frame
    frame_predictions = []  # List of (frame_idx, pred_actions, gt_actions)
    for frame_idx in frame_positions:
        state_dict = data_loader.get_state_dict(episode_idx, frame_idx, df)
        pred_actions = np.array(gpu_client.infer(state_dict))
        num_pred = len(pred_actions)
        logger.info(f"Frame {frame_idx}: model returned {num_pred} actions (chunk_steps={chunk_steps})")

        # Use min of chunk_steps and actual prediction length
        actual_steps = min(chunk_steps, num_pred)

        # Get ground truth for actual_steps
        gt_actions = np.array([
            data_loader.get_ground_truth_action(df, frame_idx + h)
            for h in range(actual_steps)
        ])

        # Truncate predictions to actual_steps
        pred_actions = pred_actions[:actual_steps]

        frame_predictions.append((frame_idx, pred_actions, gt_actions))

    # Create visualization: 4 rows x 8 columns
    fig, axes = plt.subplots(4, 8, figsize=(24, 12))
    # Get actual steps from first prediction for title
    first_pred_steps = len(frame_predictions[0][1]) if frame_predictions else 0
    fig.suptitle(
        f'Episode {episode_idx} - Action Chunk Comparison ({first_pred_steps} steps)\n'
        f'Frames: Start({frame_positions[0]}), Mid1({frame_positions[1]}), Mid2({frame_positions[2]}), End({frame_positions[3]})',
        fontsize=14
    )

    # Row labels
    row_labels = ['Start Frame', 'Middle 1', 'Middle 2', 'End Frame']

    for row, (frame_idx, pred_actions, gt_actions) in enumerate(frame_predictions):
        # Generate step range based on actual data length for this row
        actual_steps = len(pred_actions)
        step_range = np.arange(actual_steps)

        for col, name in enumerate(JOINT_NAMES):
            ax = axes[row, col]

            # Plot ground truth (blue solid)
            ax.plot(step_range, gt_actions[:, col], 'b-', linewidth=2, label='GT' if row == 0 and col == 0 else '')

            # Plot prediction (red dashed)
            ax.plot(step_range, pred_actions[:, col], 'r--', linewidth=2, label='Pred' if row == 0 and col == 0 else '')

            # Set title for top row
            if row == 0:
                ax.set_title(f'{name}', fontsize=11, fontweight='bold')

            # Set ylabel for leftmost column
            if col == 0:
                ax.set_ylabel(f'{row_labels[row]}\n(Frame {frame_idx})', fontsize=10, fontweight='bold', rotation=0, ha='right', va='center')

            ax.set_xlabel('Step', fontsize=8)
            ax.grid(True, alpha=0.3)

            # Set reasonable y-axis limits
            all_values = np.concatenate([gt_actions[:, col], pred_actions[:, col]])
            y_min, y_max = all_values.min(), all_values.max()
            margin = (y_max - y_min) * 0.1 if y_max > y_min else 0.1
            ax.set_ylim(y_min - margin, y_max + margin)

    # Create custom legend
    legend_elements = [
        Line2D([0], [0], color='b', linewidth=2, label='Ground Truth'),
        Line2D([0], [0], color='r', linestyle='--', linewidth=2, label='Predicted'),
    ]
    fig.legend(handles=legend_elements, loc='upper right', fontsize=11, bbox_to_anchor=(0.99, 0.98))

    plt.tight_layout(rect=[0.02, 0, 1, 0.96])

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    logger.info(f"Saved 4-frame action chunk visualization to: {output_path}")

    plt.close()
    data_loader.close()

    # Print summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("  4-Frame Action Chunk Visualization Summary")
    logger.info("=" * 60)
    logger.info(f"  Episode index:   {episode_idx}")
    logger.info(f"  Episode length:  {episode_length} frames")
    logger.info(f"  Requested steps: {chunk_steps} (actual: varies by model horizon)")
    logger.info(f"  Selected frames: {frame_positions}")
    for i, (frame_idx, pred, gt) in enumerate(frame_predictions):
        mae = np.mean(np.abs(pred - gt))
        actual_steps = len(pred)
        logger.info(f"    Frame {frame_idx:>4d} ({row_labels[i]:>10s}): MAE = {mae:.6f} ({actual_steps} steps)")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Offline Test Script - 4-Frame Action Chunk Visualization")
    parser.add_argument(
        '--checkpoint', type=str, 
        # default='/pfs/pfs-uaDOJM/home/maozan/code/data/checkpoints/botton_step87809_20260227', 
        default='/pfs/pfs-uaDOJM/home/maozan/code/data/checkpoints/move_step100000_20260227',
        help='Path to model checkpoint')
    parser.add_argument(
        '--data_dir', type=str,
        # default='/pfs/pfs-uaDOJM/home/maozan/code/data/opensource/rc/press_three_buttons_v21_w9h8_trimmed',
        default='/pfs/pfs-uaDOJM/home/maozan/code/data/opensource/rc/move_objects_into_box_v21_w7h6_trimmed',
        help='Path to training data directory'
    )
    parser.add_argument('--episode', type=int, default=1, help='Episode index (default: 0)')
    parser.add_argument('--chunk_steps', type=int, default=30, help='Number of steps to show in each chunk (default: 30)')
    parser.add_argument('--output', type=str, default=None, help='Output path (auto-generates if not specified)')

    args = parser.parse_args()

    visualize_4frames_action_chunks(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        episode_idx=args.episode,
        chunk_steps=args.chunk_steps,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
