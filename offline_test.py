#!/usr/bin/env python3
"""
Offline Test Script for Pi05 Policy

Randomly samples episodes from the dataset, runs inference on all frames
of each episode, and compares predicted actions with ground truth.

Usage:
    python offline_test.py --checkpoint /path/to/checkpoint \
                           --data_dir /path/to/training_data \
                           --num_episodes 5 \
                           --seed 42
"""

import argparse
import json
import logging
import random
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

    def release_episode(self, episode_idx: int):
        """Release video captures for a specific episode to free memory."""
        keys_to_remove = [k for k in self._video_captures if k.startswith(f"{episode_idx}_")]
        for key in keys_to_remove:
            cap = self._video_captures.pop(key)
            if cap is not None:
                cap.release()

    def close(self):
        for cap in self._video_captures.values():
            if cap is not None:
                cap.release()
        self._video_captures.clear()


def compute_action_error(pred_actions: np.ndarray, gt_actions: np.ndarray) -> dict:
    """Compute error metrics between predicted and ground truth actions."""
    mae = np.mean(np.abs(pred_actions - gt_actions))
    per_dim_mae = np.mean(np.abs(pred_actions - gt_actions), axis=0)
    rmse = np.sqrt(np.mean((pred_actions - gt_actions) ** 2))
    max_error = np.max(np.abs(pred_actions - gt_actions))

    return {
        'mae': float(mae),
        'rmse': float(rmse),
        'max_error': float(max_error),
        'per_dim_mae': per_dim_mae.tolist(),
    }


def evaluate_episode(
    gpu_client: GPUClient,
    data_loader: OfflineDataLoader,
    episode_idx: int,
    horizon: int,
) -> dict:
    """
    Evaluate all frames of a single episode.

    Returns:
        Dict with per-episode metrics
    """
    episode_length = data_loader.get_episode_length(episode_idx)
    df = data_loader.load_episode_data(episode_idx)
    logger.info(f"  Episode {episode_idx}: {episode_length} frames")

    frame_errors = []
    # Only test frames where a full horizon of ground truth is available
    testable_frames = episode_length - horizon

    for frame_idx in range(testable_frames):
        try:
            state_dict = data_loader.get_state_dict(episode_idx, frame_idx, df)
            pred_actions = np.array(gpu_client.infer(state_dict))

            gt_actions = np.array([
                data_loader.get_ground_truth_action(df, frame_idx + h)
                for h in range(horizon)
            ])

            min_h = min(len(pred_actions), len(gt_actions))
            error = compute_action_error(pred_actions[:min_h], gt_actions[:min_h])
            frame_errors.append(error)

            if frame_idx % 50 == 0:
                logger.info(
                    f"    Frame {frame_idx}/{testable_frames}: "
                    f"MAE={error['mae']:.6f}, RMSE={error['rmse']:.6f}"
                )

        except Exception as e:
            logger.error(f"    Error at frame {frame_idx}: {e}")
            continue

    # Release video resources for this episode
    data_loader.release_episode(episode_idx)

    if not frame_errors:
        logger.warning(f"  Episode {episode_idx}: No successful inferences")
        return {}

    # Aggregate per-episode
    avg_mae = float(np.mean([e['mae'] for e in frame_errors]))
    avg_rmse = float(np.mean([e['rmse'] for e in frame_errors]))
    avg_max_error = float(np.mean([e['max_error'] for e in frame_errors]))
    per_dim_maes = np.array([e['per_dim_mae'] for e in frame_errors])
    avg_per_dim_mae = np.mean(per_dim_maes, axis=0).tolist()

    return {
        'episode_idx': episode_idx,
        'num_frames_tested': len(frame_errors),
        'avg_mae': avg_mae,
        'avg_rmse': avg_rmse,
        'avg_max_error': avg_max_error,
        'avg_per_dim_mae': avg_per_dim_mae,
    }


JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'joint7', 'gripper']


def run_offline_test(
    checkpoint_path: str,
    data_dir: str,
    num_episodes: int = 5,
    horizon: int = 10,
    seed: int = 42,
) -> dict:
    """
    Randomly sample episodes and run offline evaluation.

    Args:
        checkpoint_path: Path to model checkpoint
        data_dir: Path to training data directory
        num_episodes: Number of episodes to randomly sample
        horizon: Action prediction horizon
        seed: Random seed for reproducibility
    """
    logger.info(f"Loading model from: {checkpoint_path}")
    policy = DummyPolicy(checkpoint_path)
    gpu_client = GPUClient(policy)

    logger.info(f"Loading data from: {data_dir}")
    data_loader = OfflineDataLoader(data_dir)

    total_episodes = data_loader.get_episode_count()
    num_episodes = min(num_episodes, total_episodes)

    # Randomly sample episodes
    random.seed(seed)
    sampled_episodes = sorted(random.sample(range(total_episodes), num_episodes))
    logger.info(f"Sampled {num_episodes}/{total_episodes} episodes: {sampled_episodes}")

    # Evaluate each episode
    episode_results = []
    for idx, ep in enumerate(sampled_episodes):
        logger.info(f"[{idx + 1}/{num_episodes}] Evaluating episode {ep}...")
        result = evaluate_episode(gpu_client, data_loader, ep, horizon)
        if result:
            episode_results.append(result)

    data_loader.close()

    if not episode_results:
        logger.error("No successful episode evaluations")
        return {}

    # Aggregate across all episodes
    overall_mae = float(np.mean([r['avg_mae'] for r in episode_results]))
    overall_rmse = float(np.mean([r['avg_rmse'] for r in episode_results]))
    overall_max_error = float(np.mean([r['avg_max_error'] for r in episode_results]))
    overall_per_dim_mae = np.mean(
        [r['avg_per_dim_mae'] for r in episode_results], axis=0
    ).tolist()

    total_frames = sum(r['num_frames_tested'] for r in episode_results)

    results = {
        'seed': seed,
        'num_episodes_tested': len(episode_results),
        'sampled_episodes': sampled_episodes,
        'total_frames_tested': total_frames,
        'overall_mae': overall_mae,
        'overall_rmse': overall_rmse,
        'overall_max_error': overall_max_error,
        'overall_per_dim_mae': overall_per_dim_mae,
        'joint_names': JOINT_NAMES,
        'per_episode': episode_results,
    }

    # Print summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("  Offline Test Results Summary")
    logger.info("=" * 70)
    logger.info(f"  Seed:              {seed}")
    logger.info(f"  Episodes tested:   {len(episode_results)}/{total_episodes}")
    logger.info(f"  Total frames:      {total_frames}")
    logger.info(f"  Overall MAE:       {overall_mae:.6f}")
    logger.info(f"  Overall RMSE:      {overall_rmse:.6f}")
    logger.info(f"  Overall Max Error: {overall_max_error:.6f}")
    logger.info("")
    logger.info("  Per-dimension MAE:")
    for name, mae in zip(JOINT_NAMES, overall_per_dim_mae):
        logger.info(f"    {name:>8s}: {mae:.6f}")
    logger.info("")
    logger.info("  Per-episode MAE:")
    for r in episode_results:
        logger.info(f"    Episode {r['episode_idx']:>4d}: MAE={r['avg_mae']:.6f}  ({r['num_frames_tested']} frames)")
    logger.info("=" * 70)

    return results


def visualize_results(
    checkpoint_path: str,
    data_dir: str,
    episode_idx: int = 0,
    frame_idx: int = 0,
    output_path: Optional[str] = None,
):
    """Visualize a single frame's prediction vs ground truth."""
    import matplotlib.pyplot as plt

    logger.info("Loading model and data...")
    policy = DummyPolicy(checkpoint_path)
    gpu_client = GPUClient(policy)
    data_loader = OfflineDataLoader(data_dir)

    df = data_loader.load_episode_data(episode_idx)
    state_dict = data_loader.get_state_dict(episode_idx, frame_idx, df)

    pred_actions = np.array(gpu_client.infer(state_dict))
    horizon = len(pred_actions)

    episode_length = data_loader.get_episode_length(episode_idx)
    gt_actions = np.array([
        data_loader.get_ground_truth_action(df, frame_idx + h)
        for h in range(min(horizon, episode_length - frame_idx))
    ])

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(f'Episode {episode_idx}, Frame {frame_idx}', fontsize=14)

    time_steps = np.arange(len(gt_actions))

    for ax, name, dim in zip(axes.flat, JOINT_NAMES, range(len(JOINT_NAMES))):
        ax.plot(time_steps, gt_actions[:, dim], 'b-', label='Ground Truth', linewidth=2)
        ax.plot(time_steps, pred_actions[:len(gt_actions), dim], 'r--', label='Predicted', linewidth=2)
        ax.set_title(name)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved visualization to: {output_path}")
    else:
        plt.show()

    data_loader.close()


def main():
    parser = argparse.ArgumentParser(description="Offline Test Script for Pi05 Policy")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument(
        '--data_dir', type=str,
        default='/pfs/pfs-uaDOJM/home/maozan/code/data/opensource/rc/task_table30_press_three_buttons_v21',
        help='Path to training data directory'
    )
    parser.add_argument('--num_episodes', type=int, default=5, help='Number of episodes to randomly sample')
    parser.add_argument('--horizon', type=int, default=10, help='Action prediction horizon')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for episode sampling')
    parser.add_argument('--visualize', action='store_true', help='Visualize a single frame')
    parser.add_argument('--episode', type=int, default=0, help='Episode index for visualization')
    parser.add_argument('--vis_frame', type=int, default=0, help='Frame index for visualization')
    parser.add_argument('--output', type=str, default=None, help='Output path (JSON results or visualization image)')

    args = parser.parse_args()

    if args.visualize:
        visualize_results(
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            episode_idx=args.episode,
            frame_idx=args.vis_frame,
            output_path=args.output,
        )
    else:
        results = run_offline_test(
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            num_episodes=args.num_episodes,
            horizon=args.horizon,
            seed=args.seed,
        )

        if args.output and results:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
