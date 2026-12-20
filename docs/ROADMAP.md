# 开发与验收

本地任务 guandan-ai-local-001。空目录初始化，独立分支 feature/guandan-lab，无远端。先完成精确可验证的决策闭环，后续按顺序接入真实环境。

|阶段|目标|状态|
|---|---|---|
|0|七张牌精确 DP、PPO、单样本复算|实施中|
|1|Rust 单副、合法动作及十万局验证|待实现|
|2|动态评分、局部估值、固定对手、续训|待实现|
|3|共享自博弈、过滤、模型池|待实现|
|4|集中估值与同预算比较|待实现|
|5|因果 Transformer、隐私与一致性|待实现|
|6|性能、复盘和版本比较|待实现|

每阶段记录命令、机器、可复核证据、局限和下一项验证。不得将短训练的胜率作为棋力结论。

## 0 已验证

M3 CPU，Python 3.11.18，PyTorch 2.5.1。运行 `python -m guandan.train --config configs/take_cards.yaml --out experiments/EXP-001`，24 轮 12312 条，5 个测试通过。见 [逐状态精确值](evidence/take.md) 与 [第 1 局真实记录](evidence/take-sample.json)。固定起点 Vπ 0.01852 → 0.99845，6 张访问 0 次且并列最优。首步取 2，δ=-0.153596，后续 GAE=0.804128，A=0.610325，标准化后 0.698642。批次 256 条，样本对 Actor 均值贡献 -0.002755，本批取 2 概率 0.603245 → 0.593184。下一阶段替换环境，保留按座位回溯及检查器。

## 1 已验证（候选 A）

`sh scripts/build.sh && python -m guandan.benchmark.engine`。M3 4 线程种子 0–99999，[100000 局](evidence/stress.json)，13402999 步，最长 194，0 异常，7.316 s。2 项 Rust、7 项 Python 测试通过，含 39 组小手牌的子集与配牌声明穷举、固定种子逐步重放。批量 PyO3 传递每桌快照和整批索引。下一步用动态评分替换随机决策。

## 2 已验证

`python -m guandan.train --config configs/mlp_ppo.yaml --out experiments/EXP-002 --rounds 1` 后 `python -m guandan.train --resume experiments/EXP-002/checkpoint.pt`。M3 CPU 合计 1056 决策，0 非法。[同牌换边报告](evidence/mlp.md)保留对规则玩家退步。按真实候选编码并共享评分，只有己方两条轨迹更新。下一步接入冻结历史版本。

## 3 已验证

`python -m guandan.train --config configs/self_play.yaml --out experiments/EXP-003`。M3 CPU 两轮 1944 条，初始版配对胜率 37.5%，9 项 Python 测试通过。强制使用历史快照的测试核对敌方事件可见、旧版本样本为零、提前出完者只在末步得分。自然运行未达到 50 万快照阈值。下一步仅替换 Critic。

## 4 已验证

`python -m guandan.train --config configs/mappo.yaml --rounds 1`。用 self_play.yaml 重跑同一轮，统一在网络初始化后重设采样种子。M3 CPU 相同 1027 条，局部与集中式 V 损失分别 0.19882 / 0.20056，采样到更新 0.460 / 0.465 秒。集中式对局部 [16 局换边](evidence/central-cross.json)胜率 56.25%（区间 37.5%–75%），平均收益 +0.0625。证据不足。下一步加入相对座位历史编码。

## 5 已验证

`python -m guandan.train --config configs/transformer_short.yaml --rounds 1 --out experiments/EXP-005`。M3 CPU 4 层 128 维 4 头，1027 决策用时 1.724 秒，596 条/s。MLP 集中式同预算 2208 条/s。实际长度中位 128.5，P95 143.5，最大 147。12 个 Python 测试通过，覆盖 256 步因果、超窗、座位分组梯度、隐藏牌交换和动作重排。[固定对战](evidence/transformer.md)对规则玩家从 25% 降至 12.5%。下一步测设备与复盘联动。
