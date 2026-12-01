# 训练记录（父子链证明）

这个目录放三条迭代线每一轮的 `training.json`（官方 `baselines/train.py` 自动生成），共 **26 份**：A 链 10 轮、B 链 6 轮、C 链 10 轮。

## 为什么放在这里

平台公告明确写了「**禁止从头训练冒充续训**」，而 `TRAINING_CHECKPOINT` 的 `parent_checkpoint_sha256` 是唯一能自证的字段。提交的 `.npz` 里**不带**这个字段（checkpoint 的 metadata 只有 `epochs / learning_rate / steps / paths` 等），所以必须把 `training.json` 一起留着，否则无法证明每一轮都真的从上一轮出发。

## 校验结果

用脚本逐轮检查每个 `parent_checkpoint_sha256` 是否落在「官方 checkpoint 或已出现过的某一轮」这个集合里：

| 链 | 轮数 | 全部 parent 可追溯 |
|---|---|---|
| A（气体分类） | 8 | ✅ |
| B（轴承 RUL） | 6 | ✅ |
| C（发动机 RUL） | 10 | ✅ |

A 链的起点对得上官方的 `checkpoint_sha256`：

```
官方 A checkpoint:  sha256:fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757
   ↓
chain_A_r01  parent = 上面这个        self = sha256:8aa73140cada...
   ↓
chain_A_r02  parent = 8aa73140...     self = sha256:f972ef52...     ← 被评估门回退
chain_A_r03  parent = 8aa73140...     self = sha256:e3c9bf73...     ← 从 r01 重新出发
```

**r03 的父不是 r02，是 r01**——因为 r02 被评估门判定为退步、回退了。这正是"评估门"该有的行为：被拒绝的那一轮不进入父链。所以链条是**一棵树，不是一条直线**；校验脚本判的是"每个父都在已知集合里"，不是"父恰好是上一轮"。

## 复现

```bash
# 每一轮都是这样产生的
python -m baselines.train --profile A \
  --train public/train.jsonl --validation public/validation.jsonl \
  --from-baseline checkpoint.npz --epochs 20 --output out/r01
# 之后每轮用上一被接受轮的 checkpoint.npz 作为 --from-baseline
```

`--from-baseline` 与 `--resume` 在官方 `train.py` 里是同一套续训语义（`baselines/train.py:74` 强制 `resume must preserve the checkpoint's random seed`），所以父子 sha 一定接得上。

## B 包的 MAE + L2 续训（`b_continuation_mae_l2.json`）

B 的六轮常规续训（改学习率 / batch）全部比 681.16 差，所以 B 现在改用镜像内的自写 trainer `harness_sdk/app/b_regularized.py`：**与官方 `train.py` 同一套续训语义与同一份产物格式**，只把损失换成 MAE、并给 `w1/w2` 加 L2 权重衰减 2.0，从官方父检查点续训 100 epoch 后输出压向训练集中位数。

| 字段 | 值 |
|---|---|
| `parent_checkpoint_sha256` | `sha256:c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4`（官方 B） |
| `initial_steps` → `final_steps` | 825 → 6325 |
| `initial_epochs` → `final_epochs` | 15 → 115 |
| 公开验证集 RMSE | 681.1598 → **470.7647**（MAE 563.1058 → 410.8751） |
| 耗时 | 0.91 s |

`training.json` 里额外写了 `configuration.loss`、`configuration.weight_decay` 与 `custom_trainer_sha256`，便于核对"权重是训练循环写出来的，不是手工改的"。



> **2026-11-25 更正**：本目录实际为 25 份（A 10 / B 5 / C 10）。B 的第 6–10 档是在平台十轮里跑的，本地只留了前 5 档 `training.json`；第 6–10 档的逐轮分数见平台试运行报告。

## formal_2（最终提交版本 sdk28 的官方记录）

`formal_2/` 下的文件是从平台正式评测报告（run `29e7ddd143494e95dac54a8f32bdb12b`）逐轮导出的**官方训练记录**：每轮的动作、父产物、选中产物、变更摘要、固定验证集指标、模型调用 id 全部来自平台，未经本地改写。三包共 30 个文件（A/B/C 各 10 轮）。

- 三包隐藏流结果：A macro-F1 `0.8780`、B RMSE `111.267`、C RMSE `52.581`（基线 `55.813`）
- 成本：prompt 15,334 + completion 7,657 = 22,991 tokens；训练 4,897 秒
- 总分：**22.9399 / 35**

本地十轮链记录（`chain_A_r01..r10`、`chain_B_r01..r06`、`chain_C_r01..r10`）是**离线探索阶段**的产物，与最终提交版本的方法不完全一致（B 的 r07–r10 未在本地重跑，最终以平台记录为准）。
