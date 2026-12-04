# 04 · ACT 基线：训练与部署管线打通

> 前置：`03-数据采集与回放.md`
> 目标：用 1 回合数据跑通「训练 → 推理 → 部署到臂」全链路
> 结果：✅ 管线通，模型能动，但 20 步训出来的只是噪声

---

## 1. 为什么先用 ACT，不直接上 VLA

| | ACT | SmolVLA |
|---|---|---|
| 本质 | 52M 的小 Transformer | 450M 视觉-语言模型 + 动作头 |
| 预训练 | ❌ 从零学 | ✅ 大量机器人数据预训练 |
| 语言指令 | ❌ | ✅ |
| Mac M4 训练 20k 步 | **~6 小时 ✅** | 不可行，要 GPU |
| 泛化 | 方块换位置就废 | 能迁移 |
| 数据需求 | 几十回合 | 官方建议 50 回合 |

**类比**：ACT 是"背课文的学生"，SmolVLA 是"学过很多科的学生"。

先用 ACT 的理由：
1. **验证管线**——训练/推理/部署哪一步出问题，能确定不是模型太大
2. **Mac 能跑**——当天看结果
3. **单一任务够用**——如果目标只是固定位置抓取

**关键**：两种策略吃同一份数据，录了不用重来。

---

## 2. ACT 模型原理

> 对应代码：`lerobot/src/lerobot/policies/act/`（`configuration_act.py` 配置，`modeling_act.py` 结构）
> 论文：ALOHA，*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*（2023）

### 2.1 一句话概括

**看一眼当前画面和关节角度 → 一次性预测未来 100 帧的动作**，而不是只预测下一帧。

| 名字里的词 | 含义 |
|---|---|
| **A**ction **C**hunking | 动作分块：一次输出一整段动作序列（chunk），而不是一帧 |
| **T**ransformer | 用 Transformer 把图像、关节状态、动作序列联系起来 |

### 2.2 输入和输出

```
输入（1 帧）                          输出（1 个 chunk）
├─ top      [1, 3, 480, 640]          └─ action [1, 100, 6]
├─ wrist    [1, 3, 480, 640]             100 帧 × 6 个关节目标角度
└─ state    [1, 6]
```

- `chunk_size = 100`：30 fps 下就是 **3.3 秒**的动作
- `n_action_steps = 100`：预测出的 100 步**全部执行完**才重新看图
- 所以 `select_action()` 返回的是 `[1, 6]`（队列里取一帧），`predict_action_chunk()` 返回 `[1, 100, 6]`

### 2.3 为什么要"一块一块"地预测

| | 每步预测 1 帧 | ACT：一次预测 100 帧 |
|---|---|---|
| 推理频率 | 每帧都要跑模型（30 次/秒） | 每 3.3 秒跑一次 |
| 动作连续性 | 帧间抖动、不连贯 | 一段内天然平滑 |
| 示教数据的利用 | 只学单步映射 | 学到"这一步到下一步"的关联 |

还有个关键点：**人示教的时候，同一画面往往有多种合理走法**（这次从左边绕、下次从右边绕）。如果只让模型对"下一帧"求平均，结果会是两种走法的中间——哪儿都不是。按整段序列学，模型能学"这 100 帧是一条完整的走法"。

### 2.4 网络结构（四段）

```
                     ┌──────────────── VAE 编码器（只在训练时用）────────────────┐
                     │  [cls] + state + 未来 100 帧动作  →  μ, log σ²  →  采样 z   │
                     └───────────────────────────┬───────────────────────────────┘
                                                 │ z (32 维)          推理时 z = 0
图像 top ──► ResNet18 ──► 300 个 token ─┐        ▼
图像 wrist ─► ResNet18 ──► 300 个 token ─┼──► Transformer 编码器（4 层）──► 记忆
state[6] ──► Linear ────► 1 个 token ────┘                                   │
                                                                            ▼
                             100 个可学习的 query ──► Transformer 解码器（1 层）──► 100 × 6 个动作
```

**① 视觉骨干：ResNet18（ImageNet 预训练）**

- 两路相机共用同一个 ResNet18，各自过一遍
- 480×640 的图缩成 **15×20 的特征图**，每个格子是一个 512 维 token
- 一路相机 300 个 token，两路就是 600 个
- 预训练权重意味着模型一开始就"会看"，不用从零学边缘和纹理——这是几十回合数据就能训出来的前提

**② Transformer 编码器（4 层，512 维，8 头）**

- 输入 token：`[z, state, 300 个 top 图像 token, 300 个 wrist 图像 token]`，共 602 个
- 图像 token 加二维正弦位置编码，让模型知道"这个特征来自画面的哪个位置"
- 这一层做的是**融合**：把"方块在画面里的位置"和"机械臂此刻的关节角度"放到同一个空间里互相参照

**③ Transformer 解码器（1 层）**

- 100 个 query，每个 query 有一个可学习的位置编码，相当于在问："第 k 帧应该做什么？"
- query 去查询编码器的记忆，输出 100 个 512 维向量，再经 `action_head`（一个 Linear）变成 100 × 6 的关节角度
- 这套"可学习 query"的做法来自 DETR（目标检测模型），所以代码里 `n_decoder_layers` 默认是 1——原论文实现有个 bug，只有第 1 层真正生效，LeRobot 为了对齐结果就沿用了

**④ VAE 编码器（4 层，只在训练时使用）**

- 输入：`[cls, state, 未来 100 帧的真实动作]`
- 输出：一个 32 维隐变量 z 的分布（均值 μ 和方差）
- **作用**：把"这段示教用的是哪种走法"压进 z。解码时给了 z，模型就知道该输出哪一种走法，不用对所有走法取平均
- **代价**：推理时没有"未来动作"，所以 z 直接取 0，用训练时学到的"平均风格"

### 2.5 损失函数

```
loss = L1(预测的 100 帧动作, 真实的 100 帧动作) + 10 × KL(z 的分布, 标准正态)
```

| 项 | 作用 |
|---|---|
| **L1** | 逐帧对比角度差，比 L2 对离群值更稳，也不会像 L2 那样鼓励"取平均" |
| **KL 项** | 约束 z 别乱跑，必须贴近标准正态分布，否则模型会把一切都塞进 z、图像就不看了。`kl_weight = 10` 是在"风格多样"和"依赖视觉"之间取的平衡 |
| **`action_is_pad` 掩码** | 回合末尾凑不够 100 帧真实动作时，补齐的那部分不计入损失 |

训练前后都有**归一化**：`state` 和 `action` 按数据集的均值和标准差缩放到 ±1 左右（`MEAN_STD` 模式），图像用 ImageNet 的均值方差。归一化用的统计量存在数据集的 `meta/stats.json` 里，随 checkpoint 一起保存——所以推理时输入原始角度就行，模型内部自动处理。

### 2.6 默认超参（本次训练用的值）

| 参数 | 值 | 含义 |
|---|---|---|
| `chunk_size` / `n_action_steps` | 100 / 100 | 一次预测并执行 100 帧 |
| `n_obs_steps` | 1 | 只看当前 1 帧（不看历史） |
| `vision_backbone` | resnet18 | ImageNet 预训练 |
| `dim_model` / `n_heads` | 512 / 8 | Transformer 宽度和头数 |
| `n_encoder_layers` / `n_decoder_layers` | 4 / 1 | |
| `dim_feedforward` | 3200 | |
| `use_vae` / `latent_dim` | true / 32 | |
| `kl_weight` | 10.0 | |
| `optimizer_lr` | 1e-5 | AdamW，weight_decay 1e-4 |
| `temporal_ensemble_coeff` | None | **时序集成默认关闭** |

> 时序集成（temporal ensembling）：如果开着，`n_action_steps` 必须是 1，模型每帧都预测 100 步，再把相邻几次预测中"指向同一时刻"的动作做指数加权平均。更平滑但推理压力大 100 倍，Mac 上不用。

---

## 3. 训练整体流程

### 3.1 全流程图

```
① 采集（03）          ② 训练（本节）                     ③ 推理验证        ④ 部署（5.2 / 5.3）
─────────────         ────────────────────────────       ───────────       ──────────────
遥操作录 N 回合   →   读数据集 → 随机采样 → 归一化    →   喂一帧数据    →   相机实时取图
LeRobotDataset        → 前向 → 算损失 → 反向 → 更新       → 跑 select_action  → 跑 select_action
meta/stats.json       → 每 log_freq 打印                  → 看 6 个角度        → 发给 follower
                      → 每 save_freq 存 checkpoint        →  是否像人           → 录成 eval_ 数据集
                      └──── 循环 steps 次 ────┘
```

### 3.2 一步训练里发生了什么

对应 `lerobot/src/lerobot/scripts/train.py` 的 `update_policy()`：

| 步骤 | 做什么 | 备注 |
|---|---|---|
| 1. 取 batch | DataLoader 随机抽 4 个时间点，每个点带上"当前帧 + 之后 100 帧动作" | 4 个 worker 并行解码视频 |
| 2. 搬到设备 | 张量 `.to("mps")` | |
| 3. 前向 | `policy.forward(batch)`：归一化 → VAE 编码器算 z → 编码器 → 解码器 → 预测动作 | |
| 4. 算损失 | L1 + 10 × KL | |
| 5. 反向 | `loss.backward()` | |
| 6. 梯度裁剪 | `clip_grad_norm_`，防止梯度爆炸 | |
| 7. 更新 | `optimizer.step()` → `zero_grad()` | AdamW，无学习率调度 |
| 8. 记录 | 每步打印 `loss / grdn / lr / updt_s / data_s` | `updt_s` 是纯训练耗时 |

**"一个样本"是什么**：不是一个回合，而是从某个回合里随机取一帧。1 回合 459 帧 ≈ 459 个样本。

**回合末尾怎么办**：第 440 帧只剩 19 帧真实动作，后面 81 帧补零并标 `action_is_pad = True`，损失里不算。

### 3.3 训练量的换算

| 量 | 怎么算 |
|---|---|
| 一步 = 4 个样本 | `batch_size = 4` |
| 20k 步 = 80,000 个样本 | |
| 50 回合 × 459 帧 ≈ 23,000 个样本 | |
| 20k 步 ≈ 把数据过 **3~4 遍** | 不是越多越好，过多会过拟合（见 7.1） |

### 3.4 产物

```
outputs/act_pick_place/checkpoints/
├── 0020000/                      ← save_freq 到点时存的，可用 --resume=true 接着训
│   └── pretrained_model/
│       ├── config.json           模型结构配置
│       ├── model.safetensors     权重
│       ├── train_config.json     完整训练参数
│       └── ...
└── last -> 0020000/              ← 部署时指这里
```

### 3.5 看训练是否正常

| 指标 | 健康 | 不对劲 |
|---|---|---|
| `loss` | 前几千步明显下降，之后缓慢变平 | 一直不降 → 数据或配置有问题 |
| `l1_loss`（终端 / wandb） | 持续下降，后期远小于 1 | 降到很低但部署失败 → 过拟合 |
| `kld_loss` | 保持在一个稳定的小值 | 接近 0 → z 没用上；很大 → 模型只靠 z 不看图 |
| `grdn` | 稳定 | 频繁很大或 NaN |

---

## 4. 最终状态

| 项目 | 值 |
|---|---|
| 模型 | `outputs/act_smoke/checkpoints/last/pretrained_model` |
| 参数量 | 52M |
| 训练 | 20 步 / 47 秒（含 MPS 预热） |
| 稳态速度 | ~1–2 秒/步 |
| 推理输入 | `state[1,6]` + `top[1,3,480,640]` + `wrist[1,3,480,640]` |
| 推理输出 | `action[1,6]` |
| 部署 | ✅ 臂能动，Ctrl+C 安全退出 |

### 训练时间估算（M4 32GB）

| 数据量 | 步数 | 预计 |
|---|---|---|
| 1 回合 | 2,000 | ~40 分钟 |
| 30 回合 | 20,000 | **~6 小时** |
| 50 回合 | 30,000 | ~9 小时 |

---

## 5. 操作命令

### 5.1 训练

```bash
conda activate lerobot
cd /Users/cherry/Downloads/robot/lerobot

lerobot-train \
  --policy.type=act \
  --policy.push_to_hub=false \
  --dataset.repo_id=cherry/so101_pick_place \
  --batch_size=4 \
  --steps=20000 \
  --output_dir=outputs/act_pick_place \
  --job_name=act_pick_place \
  --policy.device=mps \
  --wandb.enable=false
```

### 5.2 推理验证（不接臂）

```python
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("cherry/so101_pick_place")
policy = ACTPolicy.from_pretrained("outputs/act_pick_place/checkpoints/last/pretrained_model")
policy.to("mps"); policy.eval()

obs = ds[0]
batch = {k: (v.unsqueeze(0).to("mps") if hasattr(v, "unsqueeze") else v) for k, v in obs.items()}
for cam in ("top", "wrist"):
    batch[f"observation.images.{cam}"] = batch[f"observation.images.{cam}"].float() / 255

with torch.no_grad():
    action = policy.select_action(batch)
print(action[0].cpu().numpy().round(1))   # 6 个关节目标
```

### 5.3 部署到臂

```bash
lerobot-record \
  --policy.path=outputs/act_pick_place/checkpoints/last/pretrained_model \
  --robot.type=so101_follower \
  --robot.port=/dev/cu.usbmodem5CE51227511 --robot.id=my_follower \
  --robot.max_relative_target=3 \
  --robot.cameras="{ wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, warmup_s: 3}, top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, warmup_s: 3} }" \
  --dataset.repo_id=cherry/eval_act_pick_place \
  --dataset.single_task="pick up the block and place it into the box" \
  --dataset.num_episodes=1 --dataset.episode_time_s=30 \
  --dataset.fps=30 --dataset.push_to_hub=false
```

**操作**：`Recording episode 0` 后按 **→ 右箭头** 开始，不对劲 **Esc**。

**安全**：
- `max_relative_target=3` 是保险绳——每帧最多走 3% 行程，模型乱输出也只能慢慢爬
- 周围清空、手离开、电源在手边

---

## 6. 踩坑记录

### 坑 1：`policy.repo_id` 缺失

```
ValueError: 'policy.repo_id' argument missing.
```

默认要推 HuggingFace Hub。加 `--policy.push_to_hub=false` 即可，不用真的给 repo_id。

### 坑 2：`torchcodec` 找不到 FFmpeg 动态库

```
RuntimeError: Could not load libtorchcodec
Library not loaded: @rpath/libavutil.59.dylib
```

torchcodec（读视频用）找的是 conda 环境 `lib/` 下的 FFmpeg。系统有 `/opt/homebrew/bin/ffmpeg`，但 conda 环境里没有。

**修法**：

```bash
conda install -n lerobot -c conda-forge "ffmpeg=7.*" -y
```

装完 `/opt/homebrew/anaconda3/envs/lerobot/lib/libavutil.59.dylib` 就在了。

### 坑 3：带 policy 的数据集必须叫 `eval_` 开头

```
ValueError: Your dataset name does not begin with 'eval_' (so101_act_deploy_test), but a policy is provided (act).
```

LeRobot 的防呆设计：模型跑出来的回合是**评估数据**，不是示教数据。强制前缀防止混进训练集。

**修法**：`--dataset.repo_id=cherry/eval_act_pick_place`。

### 坑 4：相机索引（继承 03）

这次部署时相机又对了（`wrist=1, top=0`），因为 iPhone 关了。但要注意：**如果换了 USB 口或 iPhone 回来，索引会变**，部署前用 `live_preview.py 0 1` 确认一下。

---

## 7. 关键认知

### 7.1 训练 20 步 = 噪声

```
输出动作: [0.5, -0.7, 19.8, 76.1, 101.3, 5.3]
```

这不是"学会了一点"，是随机初始化的权重在瞎输出。1 回合 459 帧、20 步，模型连数据长什么样都没看清。

**真正的训练**需要：50 回合 × 20k 步。

### 7.2 为什么用 `lerobot-record` 而不是专门的部署命令

LeRobot 把"用 policy 跑一回合"也当作"录制"——录下来的 `eval_` 数据集就是**评估结果**：成功率、轨迹、图像全在里面。不需要另写部署脚本。

### 7.3 MPS 够用吗

- **ACT 推理**：够，30fps 能跟上
- **ACT 训练**：够，过夜
- **SmolVLA 训练**：不够，要 GPU（Colab / AutoDL）
- **SmolVLA 推理**：可能够，没测

---

## 8. 下一步

- [ ] 攒 30~50 回合，方块换 **5 个位置 × 每位置 6~10 回合**（官方建议，少于 25 回合效果差）
- [ ] 过夜训 ACT 20k 步
- [ ] 部署看成功率
- [ ] 同一批数据上 SmolVLA（Colab），对比方块换位置后谁还能工作

> 承上启下：04 打通了"学"的管线。05 是真正的"学会"——数据量到位后的第一次成功抓取。
