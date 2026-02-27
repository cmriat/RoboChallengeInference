# RoboChallengeInference 用户指南

简洁版指南：Pi05 模型适配与提交流程。

---

## 1. 环境准备

### 1.1 安装依赖

```bash
# 安装 pixi（如未安装）
curl -fsSL https://pixi.sh/install.sh | bash

# 克隆项目并安装依赖
git clone https://github.com/cmriat/RoboChallengeInference.git
cd RoboChallengeInference
git checkout dev/rc-commit
pixi install
```

### 1.2 配置路径

编辑 `demo.py`：

```python
# 第11行：Pi 项目路径
PI_PROJECT_PATH = "/path/to/your/Pi/src"

# 第49行：norm_stats 路径
NORM_STATS_PATH = "/path/to/your/norm_stats.json"
```

---

## 2. 工作流程

三个工具，职责分明：

| 工具 | 职责 | 验证内容 |
|------|------|----------|
| `test.py` | Mock 测试 | 通信协议、请求格式 |
| `offline_test.py` | 离线测试 | 4帧 action chunk 可视化对比 |
| `demo.py` | 提交评估 | 连接真实机器人 |

---

## 3. Mock 测试（test.py）

验证与 mock 服务器的通信是否正常。

### 3.1 准备数据

编辑 `mock_server/mock_settings.py`：

```python
ROBOT_TAG = 'franka'
RECORD_DATA_DIR = '/path/to/episode_data'
```

### 3.2 运行测试

```bash
# 终端1：启动 mock 服务器
cd mock_server
pixi run python mock_robot_server.py

# 终端2：运行测试
pixi run python test.py --checkpoint /path/to/checkpoint
```

**测试通过标准**：能看到推理结果输出，无报错。

---

## 4. 离线测试（offline_test.py）

可视化模型预测的 action chunk 与 GT 的对比。

### 4.1 运行

```bash
pixi run python offline_test.py \
    --checkpoint /path/to/checkpoint \
    --data_dir /path/to/training_data \
    --episode 0 \
    --chunk_steps 30
```

### 4.2 参数

| 参数 | 说明 |
|------|------|
| `--checkpoint` | 模型路径（必需） |
| `--data_dir` | 训练数据目录（LeRobot 格式） |
| `--episode` | Episode 索引（默认 0） |
| `--chunk_steps` | 显示步数（默认 30） |
| `--output` | 输出路径（可选） |

### 4.3 输出

生成 `action_chunks_4frames_episode{N}.png`，显示 4 个关键帧的 action chunk 对比。

---

## 5. 提交 RC 评估（demo.py）

### 5.1 提交步骤

1. 登录 [RoboChallenge Web](https://robochallenge.ai) 提交评估请求
2. 记录 **Run ID**
3. 运行 demo.py：

```bash
pixi run python demo.py \
    --user_token YOUR_TOKEN \
    --run_id YOUR_RUN_ID \
    --checkpoint /path/to/checkpoint
```

### 5.2 Franka 关键配置

`demo.py` 中已预配置：

```python
image_size = [224, 224]
image_type = ["high", "left_hand", "right_hand"]
action_type = "leftjoint"  # 单臂必须用 "left" 前缀
duration = 0.05

CAMERA_MAP = {
    "high": "base_1_rgb",             # 侧面摄像头
    "left_hand": "left_wrist_0_rgb",  # 手腕摄像头
    "right_hand": "base_0_rgb",       # 主环境摄像头
}
```

---

## 6. 核心概念

### 6.1 摄像头映射链路

```
平台 API          demo.py CAMERA_MAP        Pi image_keys
─────────────────────────────────────────────────────────
"high"      →     "base_1_rgb"        →     "base_1_rgb"
"left_hand" →     "left_wrist_0_rgb"  →     "left_wrist_0_rgb"
"right_hand"→     "base_0_rgb"        →     "base_0_rgb"
```

### 6.2 动作维度

| 机器人 | action_type | 维度 | 说明 |
|--------|-------------|------|------|
| Franka | `leftjoint` | 8 | 7 joints + 1 gripper |
| Franka | `leftpos` | 8 | xyz + quaternion + gripper |

### 6.3 Delta Transform

前 7 维是 delta（相对当前状态），第 8 维 gripper 是绝对值。

---

## 7. 常见问题

**Q: test.py 能评估模型精度吗？**
A: 不能。test.py 只验证通信格式，模型精度用 offline_test.py 评估。

**Q: offline_test.py 和 test.py 的区别？**
A:
- offline_test.py：直接加载训练数据，4帧可视化对比
- test.py：通过 mock 服务器走完整通信流程

**Q: 提交前必须通过哪些测试？**
A:
1. test.py 通过（验证格式）
2. offline_test.py 可视化结果合理（验证模型）

---

## 附录：规格速查

| 机器人 | 类型 | 关节数 | action_type | 摄像头数 |
|--------|------|--------|-------------|----------|
| Aloha | 双臂 | 6+1×2 | `joint` / `pos` | 3 |
| Arx5 | 单臂 | 6+1 | `leftjoint` / `leftpos` | 3 |
| Ur5 | 单臂 | 6+1 | `leftjoint` / `leftpos` | 2 |
| Franka | 单臂 | 7+1 | `leftjoint` / `leftpos` | 3 |

---

## 支持

- GitHub Issues: https://github.com/RoboChallenge/RoboChallengeInference/issues
- Discord: https://discord.gg/8pD8QWDv
