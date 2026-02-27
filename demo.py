import argparse
import logging
import sys
import json
import cv2
import numpy as np
import torch
import torch.distributed.checkpoint

# 添加 Pi 项目路径
PI_PROJECT_PATH = "/pfs/pfs-uaDOJM/home/maozan/code/Pi/src"
sys.path.insert(0, PI_PROJECT_PATH)

import pi.models_pytorch.pi0_pytorch as pi0_pytorch
import pi.models.pi_config as pi_config
from pi.models.model import Observation
from pi.training.config import TrainConfig, DatasetConfig
import pi.training.optimizer as _optimizer
from pi.models.tokenizer import PaligemmaTokenizer

from robot.interface_client import InterfaceClient
from robot.job_worker import job_loop

logging.basicConfig(
    filename='mylogfile.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s:%(message)s'
)


class DummyPolicy:
    """Pi05 Policy for Franka"""

    # 配置常量
    HORIZON = 30
    NUM_STEPS = 40  # 去噪步数
    ACTION_DIM = 8  # Franka: 7关节 + 1夹爪

    # 摄像头映射: RoboChallengeInference 平台键名 -> Pi 模型键名
    # 注意: 平台接口为双臂机器人设计，Franka 单臂没有右手摄像头，
    #       因此 "right_hand" 槽位复用为主环境摄像头
    CAMERA_MAP = {
        "high": "base_1_rgb",             # 侧面固定摄像头
        "left_hand": "left_wrist_0_rgb",  # 左腕部摄像头
        "right_hand": "base_0_rgb",       # 主环境摄像头（非右手，平台接口限制）
    }

    # norm_stats 路径
    NORM_STATS_PATH = "/pfs/pfs-uaDOJM/home/maozan/code/Pi/assets/pi05_robochallenge/franka/press_three_button/norm_stats.json"

    # 默认任务描述
    DEFAULT_PROMPT = "press three buttons"

    def __init__(self, checkpoint_path: str, num_actions_to_send: int = 30):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # 配置输出步数
        self.num_actions_to_send = num_actions_to_send
        print(f"Action chunk output steps: {num_actions_to_send}")

        self.call_count = 0

        # 1. 创建模型配置
        self.config = self._create_config()

        # 2. 初始化模型
        print("Initializing model...")
        with torch.device(self.device):
            self.model = pi0_pytorch.PI0Pytorch(self.config.model)

        # 3. 加载 FSDP checkpoint
        print(f"Loading checkpoint from {checkpoint_path}...")
        state_dict = self.model.state_dict()
        torch.distributed.checkpoint.load(state_dict, checkpoint_id=checkpoint_path)
        self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")

        # 4. 加载归一化统计
        self.norm_stats = self._load_norm_stats()

        # 5. 加载 tokenizer
        print("Loading tokenizer...")
        self.tokenizer = PaligemmaTokenizer(max_len=self.config.model.max_token_len)

        # 6. Delta transform mask (前7个是delta, 最后1个gripper是绝对值)
        self.delta_mask = np.array([True, True, True, True, True, True, True, False])

    def _create_config(self):
        """创建模型配置"""
        return TrainConfig(
            name="robochallenge_franka",
            model=pi_config.PiConfig(
                pi05=True,
                action_horizon=self.HORIZON,
                discrete_state_input=True,
                state_history_frames=1,
                state_delay_frames=0,
                image_keys=("base_0_rgb", "left_wrist_0_rgb", "base_1_rgb"),
            ),
            data=DatasetConfig(
                repo_id="dummy",  # 推理时不需要
                asset_id="pi05_robochallenge/franka/press_three_button",
                apply_delta_transform=True,
                action_sequence_keys=("action",),
                state_sequence_keys=("observation.state",),
                policy_name="robochallenge_franka",
            ),
            batch_size=1,
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=5000, peak_lr=3e-5, decay_steps=40000, decay_lr=1e-5
            ),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            ema_decay=0.999,
            pytorch_weight_path="dummy",
            overwrite=True,
        )

    def _load_norm_stats(self):
        """加载归一化统计量"""
        with open(self.NORM_STATS_PATH, 'r') as f:
            data = json.load(f)

        stats = data["norm_stats"]
        return {
            "state": {
                "q01": np.array(stats["state"]["q01"], dtype=np.float32),
                "q99": np.array(stats["state"]["q99"], dtype=np.float32),
            },
            "actions": {
                "q01": np.array(stats["actions"]["q01"], dtype=np.float32),
                "q99": np.array(stats["actions"]["q99"], dtype=np.float32),
            }
        }

    def decode_image(self, png_bytes: bytes) -> np.ndarray:
        """PNG bytes -> RGB numpy array (H, W, 3)"""
        image = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # 调整尺寸到 224x224
        if image.shape[:2] != (224, 224):
            image = cv2.resize(image, (224, 224))
        return image

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        """Quantile 归一化状态到 [-1, 1]

        与官方 pi.data._normalize_array 保持一致，包含维度裁剪逻辑
        """
        state = np.asarray(state, dtype=np.float64)
        # 维度裁剪：只取与 state 维度匹配的部分
        q01 = self.norm_stats["state"]["q01"][..., :state.shape[-1]]
        q99 = self.norm_stats["state"]["q99"][..., :state.shape[-1]]
        # 归一化公式: (x - q01) / (q99 - q01 + eps) * 2 - 1
        normalized = (state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        return normalized.astype(np.float32)

    def unnormalize_actions(self, actions: np.ndarray) -> np.ndarray:
        """反 Quantile 归一化动作

        与官方 notebook 的 _unnormalize_quantile 保持一致，包含维度检查逻辑
        """
        q01 = self.norm_stats["actions"]["q01"]
        q99 = self.norm_stats["actions"]["q99"]
        dim = q01.shape[-1]

        # 维度检查：如果 norm_stats 维度小于 actions 维度，只对前 dim 维反归一化
        if dim < actions.shape[-1]:
            # 前 dim 维反归一化，后面的维度保持不变
            unnormalized_front = (actions[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
            return np.concatenate([unnormalized_front, actions[..., dim:]], axis=-1)

        # 反归一化公式: (x + 1) / 2 * (q99 - q01 + eps) + q01
        return (actions + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01

    def delta_to_absolute(self, actions: np.ndarray, current_state: np.ndarray) -> np.ndarray:
        """将 delta actions 转换为 absolute actions"""
        # actions: (horizon, action_dim)
        # 只对 delta_mask 为 True 的维度进行累加
        abs_actions = actions.copy()
        abs_actions[:, self.delta_mask] += current_state[self.delta_mask]
        return abs_actions

    def preprocess_images(self, images_dict: dict) -> tuple[dict, dict]:
        """处理图像: bytes -> tensor

        与训练时 Observation.from_dict() 保持一致:
        uint8 (0-255) -> float32 [-1, 1]
        公式: image.float() / 255.0 * 2.0 - 1.0
        """
        images = {}
        image_masks = {}

        for rc_key, pi_key in self.CAMERA_MAP.items():
            if rc_key in images_dict and images_dict[rc_key] is not None:
                img = self.decode_image(images_dict[rc_key])
                # HWC uint8 -> CHW float32 [-1, 1] tensor -> (1, C, H, W)
                img_tensor = torch.from_numpy(img).permute(2, 0, 1).to(self.device)  # (C, H, W) uint8
                img_tensor = img_tensor.to(torch.float32) / 255.0 * 2.0 - 1.0  # 归一化到 [-1, 1]
                images[pi_key] = img_tensor.unsqueeze(0)  # (1, C, H, W)
                image_masks[pi_key] = torch.ones(1, dtype=torch.bool, device=self.device)
            else:
                # 缺失的图像用零填充 (float32, 被 mask 屏蔽)
                images[pi_key] = torch.zeros(1, 3, 224, 224, dtype=torch.float32, device=self.device)
                image_masks[pi_key] = torch.zeros(1, dtype=torch.bool, device=self.device)

        return images, image_masks

    def preprocess_state(self, action_list: list) -> tuple[torch.Tensor, np.ndarray]:
        """处理状态"""
        # action_list 是当前关节位置 (8维)
        current_state = np.array(action_list, dtype=np.float32)

        # 归一化
        normalized_state = self.normalize_state(current_state)

        # Pad 到 32 维 (模型要求)
        padded_state = np.zeros(32, dtype=np.float32)
        padded_state[:len(normalized_state)] = normalized_state

        state_tensor = torch.from_numpy(padded_state).unsqueeze(0).to(self.device)

        return state_tensor, current_state

    def tokenize_prompt(self, state: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """将状态离散化并 tokenize (Pi05 格式)

        修复：直接调用 tokenizer.tokenize(prompt, state) 让 tokenizer 内部处理
        - tokenizer 会清理 prompt: strip().replace("_", " ").replace("\n", " ")
        - tokenizer 会离散化 state 并构建完整格式: "Task: ..., State: ...;\nAction: "
        - 传入 state 才会进入 Pi05 分支，传入 None 会进入 Pi0 分支（格式不同！）
        """
        # 直接使用官方 tokenizer 接口，传入 prompt 和归一化后的 state
        # tokenizer 内部会处理离散化和 prompt 格式构建
        tokens, mask = self.tokenizer.tokenize(self.DEFAULT_PROMPT, state)

        # 转换为 tensor
        tokenized_prompt = torch.from_numpy(tokens).unsqueeze(0).to(self.device)  # (1, max_len)
        tokenized_prompt_mask = torch.from_numpy(mask).unsqueeze(0).to(self.device)  # (1, max_len)

        return tokenized_prompt, tokenized_prompt_mask

    def run_policy(self, state: dict) -> list:
        """推理入口"""
        # 1. 预处理图像
        images, image_masks = self.preprocess_images(state['images'])

        # 2. 预处理状态
        state_tensor, original_state = self.preprocess_state(state['action'])

        # 3. Tokenize prompt (使用归一化后的状态)
        tokenized_prompt, tokenized_prompt_mask = self.tokenize_prompt(
            state_tensor[0, :len(original_state)].cpu().numpy()  # 取归一化后的状态
        )

        # 4. 构建 Observation
        observation = Observation(
            images=images,
            image_masks=image_masks,
            state=state_tensor,
            tokenized_prompt=tokenized_prompt,
            tokenized_prompt_mask=tokenized_prompt_mask,
        )

        # 4. 推理
        with torch.no_grad():
            noise = self.model.sample_noise((1, self.HORIZON, 32), device=self.device)
            pred_actions = self.model.sample_actions(
                device=self.device,
                observation=observation,
                noise=noise,
                num_steps=self.NUM_STEPS
            )

        # 5. 后处理
        # 取前 8 维 (Franka 的实际动作维度)
        raw_actions = pred_actions[0, :, :self.ACTION_DIM].cpu().numpy()

        # 反归一化
        actions = self.unnormalize_actions(raw_actions)

        # Delta -> Absolute
        actions = self.delta_to_absolute(actions, original_state)

        # Receding Horizon 策略：只发送前 N 步以追求精度
        # 可通过构造参数覆盖，默认为10步
        num_actions_to_send = getattr(self, 'num_actions_to_send', 10)
        actions = actions[:num_actions_to_send]

        return actions.tolist()


class GPUClient:
    """推理客户端"""

    def __init__(self, policy):
        self.policy = policy

    def infer(self, state):
        return self.policy.run_policy(state)


def main():
    parser = argparse.ArgumentParser()

    # 9add74e8dfcc9717906cd61ae117ab12
    parser.add_argument('--user_token', type=str, required=True, help='User token')
    # e4c1db48-4859-41df-9ad2-2140ab49e440
    parser.add_argument('--run_id', type=str, required=True, help='Run ID. Get it from the detail page of your submission')
    # /pfs/pfs-uaDOJM/home/maozan/code/data/checkpoints/press_step4w
    parser.add_argument('--checkpoint', type=str, required=True, help='Checkpoint path')

    args = parser.parse_args()

    # Franka 配置
    image_size = [224, 224]
    image_type = ["high", "left_hand", "right_hand"]
    action_type = "leftjoint"  # Franka 单臂机器人必须使用 "left" 前缀
    duration = 0.05

    client = InterfaceClient(args.user_token)
    policy = DummyPolicy(args.checkpoint)
    gpu_client = GPUClient(policy)

    job_loop(client, gpu_client, args.run_id, image_size, image_type, action_type, duration)


if __name__ == '__main__':
    main()
    # python3 demo.py --user_token 9add74e8dfcc9717906cd61ae117ab12 --run_id YOUR_RUN_ID --checkpoint /path/to/your/checkpoint
