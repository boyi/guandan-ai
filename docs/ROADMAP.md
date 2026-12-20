# 开发与验收

本地任务 guandan-ai-local-001。空目录初始化，独立分支 feature/guandan-lab，无远端。先完成精确可验证的决策闭环，后续按顺序接入真实环境。

|阶段|目标|状态|
|---|---|---|
|0|七张牌精确 DP、PPO、单样本复算|已验证|
|1|Rust 单副、合法动作及十万局验证|已验证|
|2|动态评分、局部估值、固定对手、续训|已验证|
|3|共享自博弈、过滤、模型池|已验证|
|4|集中估值与同预算比较|已验证|
|5|因果 Transformer、隐私与一致性|已验证|
|6|性能、复盘和版本比较|已验证|

阶段验收覆盖本机短训练和实测。先看 [实验报告](EXPERIMENTS.md) 中的贪心退步，再按文末续做。阶段 2–3 早期运行在建模后未重设 torch 种子，从阶段 4 开始统一重设以便同轨迹比较。早期日志保留，现版复跑的具体采样量可能不同。

## 0 已验证

M3 CPU，Python 3.11.18，PyTorch 2.5.1。运行 `python -m guandan.train --config configs/take_cards.yaml --out experiments/EXP-001`，24 轮 12312 条，5 个测试通过。见 [逐状态精确值](evidence/take.md) 与 [第 1 局真实记录](evidence/take-sample.json)。固定起点 Vπ 0.01852 → 0.99845，6 张访问 0 次且并列最优。首步取 2，δ=-0.153596，后续 GAE=0.804128，A=0.610325，标准化后 0.698642。批次 256 条，样本对 Actor 均值贡献 -0.002755，本批取 2 概率 0.603245 → 0.593184。下一阶段替换环境，保留按座位回溯及检查器。

## 1 已验证（已确认 A）

`sh scripts/build.sh && python -m guandan.benchmark.engine`。M3 4 线程种子 0–99999，[100000 局](evidence/stress.json)，13402999 步，最长 194，0 异常，7.316 s。2 项 Rust、7 项 Python 测试通过，含 39 组小手牌的子集与配牌声明穷举、固定种子逐步重放。批量 PyO3 传递每桌快照和整批索引。下一步用动态评分替换随机决策。

## 2 已验证

`python -m guandan.train --config configs/mlp_ppo.yaml --out experiments/EXP-002 --rounds 1` 后 `python -m guandan.train --resume experiments/EXP-002/checkpoint.pt`。M3 CPU 合计 1056 决策，0 非法。[同牌换边报告](evidence/mlp.md)保留对规则玩家退步。按真实候选编码并共享评分，只有己方两条轨迹更新。下一步接入冻结历史版本。

## 3 已验证

`python -m guandan.train --config configs/self_play.yaml --out experiments/EXP-003`。M3 CPU 两轮 1944 条，初始版配对胜率 37.5%，9 项 Python 测试通过。强制使用历史快照的测试核对敌方事件可见、旧版本样本为零、提前出完者只在末步得分。自然运行未达到 50 万快照阈值。下一步仅替换 Critic。

## 4 已验证

`python -m guandan.train --config configs/mappo.yaml --rounds 1`。用 self_play.yaml 重跑同一轮，统一在网络初始化后重设采样种子。M3 CPU 相同 1027 条，局部与集中式 V 损失分别 0.19882 / 0.20056，采样到更新 0.460 / 0.465 秒。集中式对局部 [16 局换边](evidence/central-cross.json)胜率 56.25%（区间 37.5%–75%），平均收益 +0.0625。证据不足。下一步加入相对座位历史编码。

## 5 已验证

`python -m guandan.train --config configs/transformer_short.yaml --rounds 1 --out experiments/EXP-005`。M3 CPU 4 层 128 维 4 头，1027 决策用时 1.724 秒，596 条/s。MLP 集中式同预算 2208 条/s。实际长度中位 128.5，P95 143.5，最大 147。12 个 Python 测试通过，覆盖 256 步因果、超窗、座位分组梯度、隐藏牌交换和动作重排。[固定对战](evidence/transformer.md)对规则玩家从 25% 降至 12.5%。下一步测设备与复盘联动。

## 6 已验证

`python -m guandan.dashboard --root docs/examples`。打开 [第 5 手](http://127.0.0.1:8765/?id=EXP-006&turn=4) 或用 [README](../README.md) 的 CLI。代码内带一局和可复算样本。实际本机 experiments/ 下还有各实验模型、历史样本和诊断。Chrome 桌面与 390 px 宽度验收六页，实测从座位视角跳到 A 的第 2 次决策，检查跨实验对比、DP 页与直接链接。

* 已验证 16 个 Python 测试、3 个 Rust 测试、Ruff、Clippy。十万局复跑同 13402999 步，最长 194，0 异常，[第二次记录](evidence/stress-repeat.json)。七张牌复跑逐状态 Markdown 一致。
* 64 桌完整一轮 16410 个决策，680.86 条/s。独立 CPU 32 轮 31408 条，首尾各四轮均值 758 → 714 条/s。MPS 已跑单轮及推理扫描。保留原始失败版和同牌 64 局诊断，详见 [实测](EXPERIMENTS.md)。
* 模型池短测命令为 `python -m guandan.train --config configs/pool_short.yaml --out experiments/POOL-007 --rounds 5`，再用 `python -m guandan.train --resume experiments/POOL-007/checkpoint.pt --rounds 2`。累计 6560 条，7 轮 56 局中 12 局遇到历史策略，恢复后抽到早期和近期版本。

## 独立 DMC 与 MAPPO 对战 · 2026-12-20

按 [README](../README.md) 中的 DMC 配置训练，沿用打 2、团队终奖、模型池配比和训练种子 42。Apple M3 CPU 上，DMC-001 从零跑到 122 轮、29,056 局、2,412,044 次决策，采样和更新共 500.69 秒，非法动作 0。首轮后，2,786 个候选的浮点权重归一化检查曾触发异常。改用合法权重直接抽样，验证后从首轮检查点恢复。SCALE-001 从第 32 轮继续，最终 160 轮、31,360 局、2,408,853 次决策。

两份最终权重在 256 副新牌上换边，均采用贪心出牌。DMC 243 胜（47.46%）、96 次双上，MAPPO 269 胜（52.54%）、99 次双上。DMC 胜率的配对 95% 区间为 43.55%–51.37%。DMC 两局全胜 46 组，各胜一局 151 组，MAPPO 两局全胜 59 组。已用规则引擎重放全部 45,498 手，核对选牌、剩牌、名次及团队得分。[比赛记录与第 10881 局复盘](evidence/dmc-duel.json)保留配对得分和两份最终权重对同一手牌的估计。本机实验 DUEL-001 保留所有比赛回放。

单个训练种子的结果尚不能确定长期优势。DMC 用 MLP，MAPPO 用含历史的 Transformer 和集中式价值网络。如需归因到更新方法，下一步可用相同策略网络、多个训练种子对比。20 项 Python 测试、Ruff、JavaScript 语法和本机 Chrome 桌面及手机宽度的回放检查均已通过。

## 单框出牌助手 · 2026-12-20

[出牌助手](../README.md#给-skydive-的出牌助手)读取级牌、当前手牌及每一手公开记录。已在本机 Chrome 验证粘贴示例、复制指令、选牌顺序、过牌、非本人回合暂停和旧结果清空。DUEL-001 前 12 局共 1,047 个局面逐手校验可见特征、相对座位历史和合法候选，包含 4 次接风。每局从第一手起每隔 8 手用两种权重复算，272 次贪心选牌均与原模型输入一致。25 项 Python 测试和 3 项 Rust 测试通过。尚未与 Skydive 实际操作的游戏联调。

## 下一次会话

1. **优先查贪心退步。** 在新的独立种子上按相同有效样本和墙钟预算复核 EXP-006 的主动过牌率、PASS 与最强非 PASS 分差、对手或队友领出差别。按概率采样和贪心分开报告。固定基线、奖励、信息边界，无需先改规则。当前 32 发牌组不足以证明棋力提升。
2. **已实现未充分验证。** CUDA 尚未在本机运行。50 万间隔仅以缩短阈值验证，控制批次大小的测试已覆盖不等长梯度累积，未人为耗尽设备内存。采集器目前只收完局，截断的 GAE 只做算术测试。持续性能只到 32 轮。若要启动预计数小时或收费的实验，先提交配置、耗时依据和成本给负责人批准。
3. **待实现或待决策。** 优先评估 MPS 动态形状分桶和更紧凑的跨语言数组。未启用 KV 缓存、混合精度、动作剪枝或额外奖励。整场升级、进贡、还贡留待后续规则版本。
4. **协作状态。** 初始仓库无远端。GitHub Issue、PR、Claude GitHub Actions 审查均未执行。配置远端后再由协调者关联 Issue、推送与请求审查，不自动合并。
