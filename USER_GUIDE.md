# RoboChallengeInference 用户指南

本指南详细说明了如何将 Pi05 模型适配到 RoboChallengeInference 框架，完成从本地 Mock 测试、离线评估到最终提交 RC 评估的完整流程。

---

## 目录

1. [项目概述](#1-项目概述)
2. [环境准备](#2-环境准备)
3. [Mock 测试](#3-mock-测试)
4. [离线测试](#4-离线测试)
5. [提交 RC 评估](#5-提交-rc-评估)
6. [核心修改说明](#6-核心修改说明)
7. [常见问题](#7-常见问题)

---

## 1. 项目概述

### 1.1 与原版的主要差异

| 文件 | 改动说明 |
|------|---------|
| `demo.py` | 实现完整的 Pi05 推理逻辑（原版仅框架代码） |
| `offline_test.py` | 新增：离线评估脚本 |
| `ADAPTER_GUIDE.md` | 新增：适配指南文档 |
| `pyproject.toml` | 新增：项目配置 |
| `mock_server/mock_rc_robot.py` | 修复 Franka gripper 处理 |

### 1.2 工作流程总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                        开发测试流程                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   Step 1: Mock 测试 (本地调试)                                        │
│   ├── 启动 mock_robot_server.py                                     │
│   └── 运行 test.py 验证推理流程                                       │
│                                                                     │
│   Step 2: 离线测试 (性能评估)                                          │
│   └── 运行 offline_test.py 在训练数据上评估误差                         │
│                                                                     │
│   Step 3: RC 提交 (正式评估)                                          │
│   ├── 在 RoboChallenge Web 提交评估请求                               │
│   └── 运行 demo.py 连接真实机器人                                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. 环境准备

### 2.1 克隆项目

```bash
git clone https://github.com/cmriat/RoboChallengeInference.git
cd RoboChallengeInference
git checkout dev/rc-commit  # 切换到适配分支
```

### 2.2 安装 Pixi

本项目使用 [Pixi](https://pixi.sh) 作为包管理工具。

```bash
# 安装 pixi（如果尚未安装）
curl -fsSL https://pixi.sh/install.sh | bash

# 或使用 conda
conda install -c conda-forge pixi
```

### 2.3 安装依赖

```bash
# 安装所有依赖（包括 PyTorch、CUDA 等）
pixi install

# 激活开发环境（包含 flash-attn 等开发依赖）
pixi shell -e dev

# 或者直接运行命令
pixi run python test.py --checkpoint /path/to/ckpt
```

**主要依赖说明：**

| 依赖 | 版本 | 说明 |
|------|------|------|
| Python | 3.10 | Python 版本 |
| PyTorch | 2.7.1 | CUDA 12.9 构建 |
| transformers | 4.53.2 | HuggingFace Transformers |
| fastapi | * | Mock 服务器框架 |
| lerobot | git | 数据加载（离线测试） |

### 2.4 配置 Pi 项目路径

在 `demo.py` 中修改 Pi 项目路径：

```python
PI_PROJECT_PATH = "/path/to/your/Pi/src"
sys.path.insert(0, PI_PROJECT_PATH)
```

### 2.5 配置 norm_stats 路径

修改 `demo.py` 中的 `DummyPolicy.NORM_STATS_PATH`：

```python
NORM_STATS_PATH = "/path/to/your/norm_stats.json"
```

---

## 3. Mock 测试

Mock 测试用于在本地验证推理流程是否正确，无需连接真实机器人。

### 3.1 准备 Mock 数据

Mock 服务器需要一段录制数据来模拟真实机器人状态。数据目录结构：

```
episode_XXXXXX/
├── meta/
│   └── episode_meta.json       # 元数据（帧数等）
├── states/
│   ├── states.jsonl            # 单臂机器人状态文件
│   ├── left_states.jsonl       # 双臂左臂状态 (Aloha)
│   └── right_states.jsonl      # 双臂右臂状态 (Aloha)
└── videos/
    ├── cam_high_rgb.mp4        # 俯视摄像头
    ├── cam_wrist_left_rgb.mp4  # 左腕部摄像头
    └── cam_wrist_right_rgb.mp4 # 右腕部/主环境摄像头
```

### 3.2 配置 Mock 服务器

编辑 `mock_server/mock_settings.py`：

```python
# 机器人类型：aloha, arx5, ur5, franka
ROBOT_TAG = 'franka'

# 录制数据目录
RECORD_DATA_DIR = './20250919/press_three_buttons/data/episode_FFFFFF'
```

### 3.3 启动 Mock 服务器

**终端 1：**

```bash
cd mock_server
pixi run python mock_robot_server.py
```

服务器将在 `http://127.0.0.1:9098` 启动。

### 3.4 运行测试脚本

**终端 2：**

```bash
pixi run python test.py --checkpoint /path/to/your/checkpoint
```

### 3.5 测试参数说明

`test.py` 中的关键配置：

```python
image_size = [224, 224]                    # 图像尺寸
image_type = ["high", "left_hand", "right_hand"]  # 摄像头类型
action_type = "leftjoint"                  # 控制类型（单臂机器人必须加 "left" 前缀）
duration = 0.05                            # 每步时长（秒）
```

### 3.6 验证输出

正常运行时，你应该看到类似输出：

```
[2025-xx-xx xx:xx:xx] INFO: Started robot
[2025-xx-xx xx:xx:xx] INFO: get_robot_state time: 0.02
[2025-xx-xx xx:xx:xx] INFO: Inference result: [[0.1, 0.2, ...], ...]
```

---

## 4. 离线测试

离线测试在训练数据上评估模型性能，计算预测动作与真实动作的误差。

### 4.1 数据格式要求

离线测试使用 LeRobot 格式的训练数据：

```
training_data/
├── meta/
│   ├── info.json              # 数据集信息
│   └── episodes.jsonl         # Episode 元数据
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet
│       ├── episode_000001.parquet
│       └── ...
└── videos/
    └── chunk-000/
        ├── observation.images.main/
        │   └── episode_000000.mp4
        ├── observation.images.handeye/
        │   └── episode_000000.mp4
        └── observation.images.side/
            └── episode_000000.mp4
```

### 4.2 运行离线测试

```bash
pixi run python offline_test.py \
    --checkpoint /path/to/your/checkpoint \
    --data_dir /path/to/training_data \
    --num_episodes 5 \
    --horizon 30 \
    --seed 42
```

### 4.3 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--checkpoint` | str | 必需 | 模型 checkpoint 路径 |
| `--data_dir` | str | 必需 | 训练数据目录 |
| `--num_episodes` | int | 5 | 随机采样的 episode 数量 |
| `--horizon` | int | 10 | 动作预测长度 |
| `--seed` | int | 42 | 随机种子（可复现） |
| `--output` | str | None | 结果保存路径（JSON） |
| `--visualize` | flag | - | 可视化模式 |

### 4.4 输出解读

```
======================================================================
  Offline Test Results Summary
======================================================================
  Seed:              42
  Episodes tested:   5/100
  Total frames:      1250
  Overall MAE:       0.012345
  Overall RMSE:      0.023456
  Overall Max Error: 0.045678

  Per-dimension MAE:
      joint1: 0.010234
      joint2: 0.011234
      ...
     gripper: 0.008765

  Per-episode MAE:
    Episode    0: MAE=0.011234  (250 frames)
    Episode   15: MAE=0.013456  (248 frames)
    ...
======================================================================
```

### 4.5 可视化预测结果

```bash
pixi run python offline_test.py \
    --checkpoint /path/to/checkpoint \
    --data_dir /path/to/data \
    --visualize \
    --episode 0 \
    --vis_frame 50 \
    --output prediction_vs_gt.png
```

这将生成预测动作与真实动作的对比图。

---

## 5. 提交 RC 评估

### 5.1 在 RoboChallenge Web 提交

1. 登录 [RoboChallenge Web](https://robochallenge.ai)
2. 提交评估请求
3. 在 "My Submission" 页面查看详情
4. 记录 **Run ID**（后续运行需要）

### 5.2 运行 demo.py

```bash
pixi run python demo.py \
    --user_token YOUR_USER_TOKEN \
    --run_id YOUR_RUN_ID \
    --checkpoint /path/to/your/checkpoint
```

### 5.3 参数说明

| 参数 | 说明 |
|------|------|
| `--user_token` | 你的用户令牌（从网站获取） |
| `--run_id` | 评估请求的 Run ID |
| `--checkpoint` | 模型 checkpoint 路径 |

### 5.4 执行流程

1. **等待分配**：网站或邮件通知任务已分配
2. **确保程序运行**：在分配的时间段内保持 `demo.py` 运行
3. **正常退出**：任务完成后程序将自动退出
4. **查看结果**：在 "My Submissions" 页面查看评估结果

### 5.5 重要配置

`demo.py` 中针对 Franka 的配置：

```python
# 图像配置
image_size = [224, 224]
image_type = ["high", "left_hand", "right_hand"]

# 控制配置
action_type = "leftjoint"  # 单臂机器人必须使用 "left" 前缀
duration = 0.05            # 每步 50ms
```

---

## 6. 核心修改说明

### 6.1 图像预处理

```python
# 归一化到 [-1, 1]（与训练保持一致）
img_tensor = img_tensor.to(torch.float32) / 255.0 * 2.0 - 1.0
```

### 6.2 状态归一化

```python
# Quantile 归一化
normalized = (state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
```

### 6.3 摄像头映射

平台接口设计为双臂机器人，Franka 单臂需要映射：

```python
CAMERA_MAP = {
    "high": "base_1_rgb",             # 侧面固定摄像头
    "left_hand": "left_wrist_0_rgb",  # 腕部摄像头
    "right_hand": "base_0_rgb",       # 主环境摄像头（复用 right_hand 槽位）
}
```

### 6.4 Tokenizer 调用（关键！）

```python
# 必须传入 state 才能进入 Pi05 分支
tokens, mask = self.tokenizer.tokenize(prompt, state)  # ✓ 正确

# 不传 state 会进入 Pi0 分支（格式不同！）
tokens, mask = self.tokenizer.tokenize(prompt)  # ✗ 错误
```

### 6.5 Delta Transform

前 7 个关节是 delta 值，需要累加到当前状态；gripper 是绝对值：

```python
delta_mask = [True, True, True, True, True, True, True, False]
abs_actions[:, delta_mask] += current_state[delta_mask]
```

---

## 7. 常见问题

### Q1: Mock 服务器无法启动？

**可能原因：**
- 端口 9098 被占用
- 数据目录路径错误
- 视频文件不存在或损坏

**解决方案：**
```bash
# 检查端口
lsof -i :9098

# 验证数据目录
ls -la /path/to/episode_XXXXXX/
```

### Q2: 推理结果全为 0 或 NaN？

**可能原因：**
- checkpoint 加载失败
- norm_stats 路径错误
- 图像预处理错误

**排查步骤：**
```python
# 在 demo.py 中添加调试
print(f"State: {state['action']}")
print(f"Normalized state: {normalized_state}")
print(f"Raw prediction: {pred_actions}")
```

### Q3: 动作维度不匹配？

**检查以下配置：**

| 机器人 | action_type | 动作维度 |
|--------|-------------|----------|
| Franka | `leftjoint` | 8 (7 joints + 1 gripper) |
| Ur5 | `leftjoint` | 7 (6 joints + 1 gripper) |
| Arx5 | `leftjoint` | 7 (6 joints + 1 gripper) |
| Aloha | `joint` | 14 (双臂) |

### Q4: 离线测试找不到视频文件？

**检查摄像头映射：**
```python
# offline_test.py 中的映射
CAMERA_VIDEO_MAP = {
    "main": "observation.images.main",
    "handeye": "observation.images.handeye",
    "side": "observation.images.side",
}
```

确保训练数据目录结构与映射一致。

### Q5: RC 评估时连接超时？

**检查：**
1. 网络连接是否正常
2. user_token 是否正确
3. run_id 是否与提交对应
4. 是否在分配的时间窗口内

---

## 附录：机器人规格速查

| 机器人 | 类型 | 关节数 | 动作维度 (joint) | 动作维度 (pos) | 摄像头数量 |
|--------|------|--------|------------------|----------------|------------|
| Aloha | 双臂 | 6+1×2 | 14 | 16 | 3 |
| Arx5 | 单臂 | 6+1 | 7 | 7 | 3 |
| Ur5 | 单臂 | 6+1 | 7 | 8 | 2 |
| Franka | 单臂 | 7+1 | 8 | 8 | 3 |

---

## 联系支持

- **GitHub Issues:** https://github.com/RoboChallenge/RoboChallengeInference/issues
- **Discord:** https://discord.gg/8pD8QWDv
- **Email:** support@robochallenge.ai
