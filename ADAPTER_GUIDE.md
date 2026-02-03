# RoboChallengeInference 适配指南

## 概述

将自定义训练的 checkpoint 适配到 RoboChallengeInference 项目进行 mock 推理测试。

---

## 核心流程

```
┌─────────────────────────────────────────────────────────────┐
│  Mock 推理流程                                                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. 启动 mock_robot_server.py                                │
│     └─> 读取录制数据 (视频 + 状态) 模拟真实机器人              │
│                                                             │
│  2. 运行 test.py                                             │
│     └─> 连接 mock server                                    │
│     └─> 调用 GPUClient.infer() 推理                          │
│     └─> 发送动作回 mock server                              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 步骤 1: 配置 Mock 数据

编辑 `mock_server/mock_settings.py`：

```python
# 机器人类型
ROBOT_TAG = 'franka'  # 可选: aloha, arx5, ur5, franka

# 录制数据目录 (需要准备)
RECORD_DATA_DIR = '/path/to/recorded/data/episode_XXXXXX'
```

### 录制数据结构

```
episode_XXXXXX/
├── meta/
│   └── episode_meta.json
├── states/
│   ├── left_states.jsonl   (双臂需要)
│   └── right_states.jsonl  (双臂需要)
└── videos/
    ├── cam_wrist_left_rgb.mp4
    ├── cam_wrist_right_rgb.mp4
    └── cam_high_rgb.mp4
```

---

## 步骤 2: 实现推理逻辑

修改 `demo.py` 中的 `GPUClient` 类：

### 核心代码结构

```python
import sys
import cv2
import numpy as np

# 添加你的项目路径
sys.path.insert(0, "/path/to/your/Pi/src")

from robot.interface_client import InterfaceClient
from robot.job_worker import job_loop


class GPUClient:
    """推理客户端"""

    def __init__(self, checkpoint_path):
        """加载你的模型"""
        self.checkpoint_path = checkpoint_path
        # TODO: 加载你的模型
        # self.policy = load_your_model(checkpoint_path)

    def decode(self, b: bytes):
        """解码 PNG 图像字节 -> RGB numpy array"""
        image = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def infer(self, state):
        """
        推理入口

        Args:
            state: dict {
                'images': {
                    'high': bytes,        # PNG图片
                    'left_hand': bytes,
                    'right_hand': bytes
                },
                'action': [float, ...],   # 当前关节位置
                'timestamp': float,
                'state': 'normal',
                'pending_actions': int
            }

        Returns:
            list of actions: [
                [j0_L, ..., jg_L, j0_R, ..., jg_R],  # 步骤1
                [j0_L, ..., jg_L, j0_R, ..., jg_R],  # 步骤2
                ...
            ]
        """
        # 1. 解码图像
        images = {
            'high': self.decode(state['images']['high']),
            'left_hand': self.decode(state['images']['left_hand']),
            'right_hand': self.decode(state['images']['right_hand']),
        }

        # 2. 准备输入 (根据你的模型调整)
        current_qpos = np.array(state['action'], dtype=np.float32)

        # 3. 调用模型推理
        # actions = self.policy.predict(images, current_qpos)

        # TODO: 替换为实际推理
        actions = np.zeros((16, 14), dtype=np.float32)  # 16步, 14维

        return actions.tolist()
```

---

## 步骤 3: 运行测试

### 终端 1: 启动 Mock Server

```bash
cd /path/to/RoboChallengeInference/mock_server
python3 mock_robot_server.py
```

### 终端 2: 运行测试

```bash
cd /path/to/RoboChallengeInference
python3 test.py --checkpoint /path/to/your/checkpoint
```

---

## 动作维度说明

| 机器人 | 控制模式 | 动作维度 |
|--------|----------|----------|
| **Aloha** (双臂) | joint | 14: `[左6关节, 左夹爪, 右6关节, 右夹爪]` |
| Aloha | pos | 16: `[左xyz四元数, 左夹爪, 右xyz四元数, 右夹爪]` |
| **Arx5** (单臂) | joint | 7: `[6关节, 夹爪]` |
| **Ur5** (单臂) | joint | 7: `[6关节, 夹爪]` |
| **Franka** (单臂) | joint | 8: `[7关节, 夹爪]` |

---

## test.py 默认配置

```python
image_size = [224, 224]
image_type = ["high", "left_hand", "right_hand"]
action_type = "joint"
duration = 0.05
```

根据你的机器人类型在 `test.py` 中调整这些参数。

---

## 参考示例

`simple_pi05_stack_bowls` 分支有完整的参考实现：

```bash
git checkout simple_pi05_stack_bowls
```

---

## 常见问题

**Q: 没有录制数据怎么办？**
A: 需要先在真实机器人或仿真环境中录制一episode数据。

**Q: 如何调试？**
A: 在 `infer()` 中添加打印，查看图像和状态数据是否正确。

**Q: 模型输入格式不匹配？**
A: 在 `infer()` 中根据你的模型要求转换数据格式。
