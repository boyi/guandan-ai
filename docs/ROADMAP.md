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

## 全级牌续训与出牌助手 · 2026-12-20

两支队沿用原有检查点、优化器、规则和团队收益。训练和评估命令见 [README](../README.md#训练-2-到-a-的全部级牌)。[分级统计](evidence/all-levels.json)按 2 到 A 排列。核对过两份起始权重与原版各层完全一致。本次采样按局号轮换 13 个级牌，续训前的约 241 万条决策仍都来自打 2。两支队均无非法出牌。

|实验|新增局数|每级局数|新增决策|采样及更新秒数|对规则胜率变化，416 局|另批新版对原版，1,664 局|
|---|---:|---:|---:|---:|---:|---:|
|DMC-ALL-001 第 123–136 轮|3,200|246–247|264,236|77.35|54.6% → 68.0%|1,075 胜，64.6%|
|MAPPO-ALL-001 第 161–174 轮|3,584|275–276|278,247|337.09|52.2% → 57.5%|910 胜，54.7%|

独立复测按 832 副牌换边，打 3 到 A 时 DMC 赢 1,018 / 1,536，MAPPO 赢 843 / 1,536。各级仅 64 副牌。另用 512 副牌专测打 2，DMC 仅 401 / 1,024（95% 区间 36.3%–41.7%），MAPPO 为 517 / 1,024（48.0%–52.8%）。助手保留原版打 2，打 3 到 A 使用续训版。下一轮需关注打 2 退步和单级牌差异，单次续训无法证明每个级牌都提高了。

[DUEL-ALL-001](http://127.0.0.1:8765/?id=DUEL-ALL-001) 用两份续训版直接比赛，全程含打 2。DMC 胜 232 / 416，配对区间 51.4%–60.3%。逐手重放 40,234 次动作，核对了实牌、剩牌、名次和得分。42 项 Python 测试、3 项 Rust 测试、Ruff、Clippy 和 JavaScript 语法检查通过。在本机 Chrome 验证分级表、固定开局切换、新旧实验对比、比赛回放和桌面及手机宽度的 JSON 助手。两种算法在全部 13 个级牌上的本机接口返回均合法。尚未接入 Skydive 实际操作的游戏。

## 全级牌对战复核与红心 2 · 2026-12-20

对 DUEL-ALL-001、CHECK-ALL-001 和 CHECK-TWO-001 共 3,104 局、290,338 手做了[回放复核](evidence/duel-audit.json)。从初始手牌和公开动作独立重算轮次、接风、剩牌、名次、团队收益和分级统计。合法集合复用 Rust 牌型枚举。按局重建模型可见输入，检查选中动作是否达到该模型最高分，允许浮点误差。原 416 局交换模型参数顺序重赛后逐副得分反向对应。各模型与自身各打 104 局，胜率均为 50%。44 项 Python 测试通过。

两份续训版交换参数顺序，改用新牌复测。[轮换级牌 1,664 局](http://127.0.0.1:8765/?id=CHECK-ALL-001) DMC 908 胜（54.57%），双上 544 比 225。[固定打 2 的 1,024 局](http://127.0.0.1:8765/?id=CHECK-TWO-001) MAPPO 654 胜（63.87%）。不能用这两个模型的结果判断算法优劣。另在临时对照中让双方有走完选项时只在这些动作中贪心选择，同一批 1,664 局中 DMC 赢 871 局（52.34%）。此项同时改变双方行为，无法单独归因于红心 2。没有更改训练、正式比赛或助手策略。

打 3 到 A 时，MAPPO 在有普通红心 2 且能一手走完的 514 次决策中放弃了 234 次，无红心 2 时为 33 / 1,175。按决策计数，同一局可能重复出现。在另一个配对分析中，只保留手里恰有一张红心 2、可换成未持有且未出尽的另一花色 2、引擎重新枚举后所有动作逐一对应的局面。每个局面先对替换花色取均值，再对局面等权平均。复测有 234 个合格局面，走完的平均策略概率从 75.65% 变为 96.29%。这两处 234 对应不同集合。策略概率与贪心比赛的实际出牌频率分开解读。

[第 73 局第 88 手](http://127.0.0.1:8765/?id=DUEL-ALL-001&game=73&turn=87&seat=B)打 Q，队友 D 已头游，B 领出。♦2 ♥2 直接双上的概率为 0.003874%，换成 ♦2 ♠2 后为 95.8735%。两组都只有两种单张和一种对子，强度均为 2。续训前的 SCALE-001 在这两组的概率分别为 0.004157% 和 51.676%。这些结果支持模型沿用了打 2 时的保牌偏好，不能证明网络内部将级牌识别为 2。

复查已有文件时按各场比赛的参数顺序传入本机可信权重。省略 `--actors` 可只查回放和统计。

```bash
python -m scripts.audit_duel experiments/DUEL-ALL-001 --actors experiments/DMC-ALL-001/actor.pt experiments/MAPPO-ALL-001/actor.pt
python -m scripts.audit_duel experiments/CHECK-ALL-001 --actors experiments/MAPPO-ALL-001/actor.pt experiments/DMC-ALL-001/actor.pt
python -m scripts.audit_duel experiments/CHECK-TWO-001 --actors experiments/MAPPO-ALL-001/actor.pt experiments/DMC-ALL-001/actor.pt
```

## 从零训练全部级牌 · 2026-12-20

在本机 M3 CPU 用种子 42 从随机权重开始训练。两份初始策略参数均与重新初始化的网络逐项相等，初始对手池为空，后续只引入本实验的快照。训练规则、终奖和输入不变。两队都在首次达到 240 万次有效决策的轮末停止，每轮覆盖所有级牌，非法出牌为零。完整统计见[实验记录](evidence/scratch-levels.json)，模型和回放保留在本机 experiments 下。

|模型|训练轮数|训练局数|每级局数|决策数|采样与更新|对规则 AI，416 局|对规则 AI，另 1,664 局|
|---|---:|---:|---:|---:|---:|---:|---:|
|MAPPO-SCRATCH-001|121|27,648|2,126–2,127|2,412,530|3,328.9 秒|316 胜，75.96%|1,217 胜，73.14%|
|DMC-SCRATCH-001|123|28,224|2,171–2,172|2,416,715|823.6 秒|272 胜，65.38%|1,126 胜，67.67%|

两份训练有并发时段。DMC 的 MLP 估算动作收益，更新时只重算已选动作。MAPPO 的 Transformer 处理公开历史，更新时计算所有合法动作的分布和独立的集中式价值网络。运行时间还受实际更新轮数和并发负载影响。

按同一批 416 局固定发牌，MAPPO 第 14、30、62、91、121 轮各赢 225、266、307、304、316 局。另用 832 副牌换边，对规则 AI 的胜率从[第 14 轮](http://127.0.0.1:8765/?id=MAPPO14-RULE-001)的 54.39% 提升到[第 121 轮](http://127.0.0.1:8765/?id=MAPPO121-RULE-001)的 73.14%（95% 区间 71.03%–75.18%）。[DMC 对规则](http://127.0.0.1:8765/?id=DMC123-RULE-001)使用相同发牌。

[两队直接对战](http://127.0.0.1:8765/?id=DUEL-SCRATCH-001)使用另 832 副牌。MAPPO 986 胜，DMC 678 胜，双上 489 比 199。MAPPO 的配对胜率区间为 57.0%–61.4%。已复核 151,246 手的贪心出牌、轮转和计分。仅测试了一次训练种子，两套网络也不同。

在原 CHECK-ALL-001 的 MAPPO 座位上，用同一组打 3 到 A 的 1,689 次走完机会复算。上一版 MAPPO 选走完 1,422 次，从零版选走完 1,648 次。234 组普通红心 2 的换花色对照中，走完的平均概率从旧版 75.65% 与 96.29% 变为 99.12% 与 99.14%。这批局面来自旧版轨迹，仅用于诊断。原第 10881 局第 45 手打 2、手持 AAA22 的问题仍存在。两支新队都先出对 2，MAPPO 给直接走完约 0.10%，DMC 给对 2 和三带对的 Q 值分别为 0.557 和 0.453。

另以种子 1003200000 各打 1,664 局全级牌，新 MAPPO 对 MAPPO-ALL-001 胜率 63.76%，新 DMC 对 DMC-ALL-001 胜率 55.65%。打 2 用种子 1003300000 各打 512 局，新 MAPPO 对 SCALE-001 胜率 40.63%，新 DMC 对 DMC-001 胜率 36.91%。单级牌专训版仍有优势，未修改 Skydive 默认模型。

以下命令用于复现实验，训练和比赛输出目录需要尚未存在。局面复算依赖本机 CHECK-ALL-001 的回放。45 项 Python 测试通过，已在本机 Chrome 验证分级看板与对战回放。

```bash
python -u -m guandan.train --config configs/transformer_mappo.yaml --out experiments/MAPPO-SCRATCH-001 --level all --rounds 160 --target-samples 2400000 --evaluation-games 416
python -u -m guandan.train --config configs/dmc.yaml --out experiments/DMC-SCRATCH-001 --level all --rounds 160 --target-samples 2400000 --evaluation-games 416
python -m guandan.duel --agent-a experiments/DMC-SCRATCH-001/actor.pt --agent-b experiments/MAPPO-SCRATCH-001/actor.pt --names DMC MAPPO --level all --games 1664 --seed 1003100000 --out experiments/DUEL-SCRATCH-001
python -m guandan.duel --agent-a experiments/MAPPO-SCRATCH-001/actor.pt --agent-b rule --names MAPPO-v121 规则AI --games 1664 --level all --seed 1003400000 --out experiments/MAPPO121-RULE-001
python -m guandan.duel --agent-a experiments/DMC-SCRATCH-001/actor.pt --agent-b rule --names DMC-v123 规则AI --games 1664 --level all --seed 1003400000 --out experiments/DMC123-RULE-001
python -m scripts.compare_finishes experiments/CHECK-ALL-001 --team MAPPO --actors experiments/MAPPO-ALL-001/actor.pt experiments/MAPPO-SCRATCH-001/actor.pt experiments/DMC-ALL-001/actor.pt experiments/DMC-SCRATCH-001/actor.pt
```

## 出牌助手统一启用新版 MAPPO · 2026-12-21

按用户选择，打 2 到 A 全部使用 MAPPO-SCRATCH-001 的最终权重。旧模型保留用于复盘。手牌和完整历史的输入格式不变。仅提供当前局面时，仍用这份模型，以空历史推理并给出提示，这种用法的胜率未单独评估。旧请求指定 DMC 时会提示并使用 MAPPO。

46 项 Python 测试通过。本机 8766 服务已重启，13 个级牌各抽两次有多种合法选项的决策，完整历史的 26 次出牌与 DUEL-SCRATCH-001 回放一致，仅当前局面的 26 次建议都合法。在 Chrome 验证了打 2、Q、A 的版本显示和旧请求兼容。

## DMC 递减学习率和探索率 · 2026-12-21

保留 DMC-SCRATCH-001 作为固定版。DMC-DECAY-001 用同一种子 42 从零训练，除递减计划外配置相同。初始权重、第 27 轮和第 52 轮的权重分别逐项相等。前 52 轮的决策数和 DMC 指标也逐轮一致。第 53 轮开始降低学习率和探索率，第 113 轮起保持 0.00005 和 1%。递减版共训练 122 轮、28,800 局、2,418,523 次决策，采样与更新用时 509.77 秒，每轮覆盖 13 个级牌，无非法出牌。两版都在首次达到 240 万次决策的轮末结束。

[终版同牌复测](http://127.0.0.1:8765/?id=DMC-DECAY-001&view=evaluation)使用预留的新牌，从种子 1004100000 开始，每个级牌 128 副，交换双方后共 3,328 局。对规则 AI，固定版 2,216 胜（66.59%），递减版 2,324 胜（69.83%）。按每副牌两版的胜率差配对重采样 5,000 次，平均提升 3.25 个百分点，95% 区间为 +1.20 至 +5.26 个百分点。平均团队得分从 +0.335 增至 +0.412。训练报告中的 416 局自动评估另用一批牌。

以下[分阶段数据](evidence/dmc-decay.json)沿用种子 1003400000 的 1,664 局，供观察训练趋势。前两个检查点已确认权重完全相同，复用固定版结果。各阶段有重叠发牌，不能当作多次独立实验。

|累计决策约数|固定版对规则 AI|递减版对规则 AI|胜率差（百分点）|
|---|---:|---:|---:|
|50 万|64.60%|64.60%|0.00|
|100 万|68.39%|68.39%|0.00|
|150 万|66.29%|67.49%|+1.20|
|200 万|69.29%|72.90%|+3.61|
|240 万|67.67%|71.94%|+4.27|

[两版直接交手](http://127.0.0.1:8765/?id=DUEL-DECAY-001)另用 832 副牌，递减版 897 胜（53.91%，95% 区间 51.80%–56.19%），双上 369 比 218。已重放并复核 152,336 次出牌、轮次、名次和得分。[对 MAPPO-SCRATCH-001](http://127.0.0.1:8765/?id=DECAY-MAPPO-001)沿用 DUEL-SCRATCH-001 的 1,664 局发牌。固定版 678 胜（40.75%），递减版 768 胜（46.15%），配对提升 5.41 个百分点，95% 区间为 +2.40 至 +8.41 个百分点。所有对战均取最高分动作。区间只反映发牌波动。只跑了一个训练种子，且同时调整了两项参数，无法单独归因，或判断两种算法的收敛速度和上限。出牌助手仍使用 MAPPO-SCRATCH-001。

两版直接交手时，能走完却未走完的决策分别是固定版 47 / 2,003 和递减版 173 / 2,622。为排除两边所遇局面不同的影响，另取 CHECK-ALL-001 中 MAPPO 座位打 3 到 A 的同一批 1,689 个走完机会复算。固定版放弃 31 次，递减版放弃 70 次。其中能直接拿头游的 766 次机会分别放弃 18 和 56 次，能直接双上的 227 次机会分别放弃 1 和 6 次。这些是决策次数，同一局可能出现多次。

[第 10881 局第 45 手](http://127.0.0.1:8765/?id=SCALE-001&game=10881&turn=44&seat=A)打 2，A 座可领出三带对拿头游。递减版给对 2 的 Q 值为 0.634，给三带对 0.564，仍选对 2。Q 表示估计的团队终局得分。49 项 Python 测试通过，在本机 Chrome 验证了同牌对照、参数曲线和两组新对战回放。

以下命令补充 README 的复现步骤，使用本机已有的历史实验和可信权重。

```bash
python -m guandan.duel --agent-a experiments/DMC-DECAY-001/actor.pt --agent-b experiments/MAPPO-SCRATCH-001/actor.pt --names 递减版 MAPPO --games 1664 --level all --seed 1003100000 --out experiments/DECAY-MAPPO-001
python -m scripts.audit_duel experiments/DUEL-DECAY-001 --actors experiments/DMC-DECAY-001/actor.pt experiments/DMC-SCRATCH-001/actor.pt
python -m scripts.compare_finishes experiments/CHECK-ALL-001 --team MAPPO --actors experiments/DMC-SCRATCH-001/actor.pt experiments/DMC-DECAY-001/actor.pt
python -m guandan.compare --experiment experiments/SCALE-001 --game 10881 --history-end 44 --actors experiments/DMC-SCRATCH-001/actor.pt experiments/DMC-DECAY-001/actor.pt --q-values
```

## MAPPO 学习率与剩牌特征 · 2026-12-21

原版 V1 是出牌助手当前使用的 MAPPO-SCRATCH-001。V2、V3、V4 在同一台 M3 上按顺序从零训练。含各自自动评估，共用 3 小时 17 分钟。各版种子 42，每轮覆盖所有 13 个级牌，训练期间非法出牌均为零。沿用原规则、团队终奖、集中式价值网络与自我博弈对手比例。对局仍由策略网络选择，不强制走完。训练和固定发牌评估的复现命令见 [README](../README.md#mappo-学习率和剩牌特征)。

|版本|相对 V1 的变化|轮数|训练局数|累计决策|采样与更新秒数|最后 30 轮提前停止次数|最后 30 轮有效 Epoch|
|---|---|---:|---:|---:|---:|---:|---:|
|V1|基线|121|27,648|2,412,530|3,328.9|29|1.66|
|V2|递减策略学习率|120|28,928|2,414,064|4,756.2|1|3.99|
|V3|加入剩牌特征|128|31,104|2,400,515|3,340.9|30|1.46|
|V4|两项都用|130|31,616|2,409,223|3,508.3|4|3.77|

在[四版同牌对照](http://127.0.0.1:8765/?id=MAPPO-V4-001&view=evaluation)中，每个版本的首次快照对规则 AI 打同一批 832 局。终版换一批 1,664 局，每级 64 副，换边后各 128 局。表中平均得分和差值均取终版。配对差值以每副牌为单位重采样 5,000 次。训练报告的自动评估另用 416 局。

|版本|约 50 万次时胜率|终版胜局|终版胜率|平均团队得分|比 V1 多赢的百分点及 95% 区间|
|---|---:|---:|---:|---:|---:|
|V1|58.41%|1,196|71.88%|+0.462|基线|
|V2|60.82%|1,212|72.84%|+0.477|+0.96（−1.68 至 +3.61）|
|V3|71.88%|1,556|93.51%|+0.832|+21.63（+19.41 至 +23.86）|
|V4|81.01%|1,531|92.01%|+0.793|+20.13（+17.91 至 +22.42）|

四版共有的 71 组策略初始权重逐项相同，V3、V4 多出的投影参数初始为零。V1 与 V2 在第一轮更新后就开始出现数值差异。V3 和 V4 在开始递减前的首次快照对规则 AI 已差 76 胜。每组只跑一个训练种子，以上区间仅反映发牌不确定性。学习率递减让后期每轮更新次数更接近计划的 4 次，未显示出稳定的额外胜率收益。

### 与原版直接交手

另用相同的 832 副新牌，各换边一次。三场都让 V1 使用固定权重、按概率最大动作出牌。每场的区间按整副牌重采样。

|新队|胜局 / 1,664|胜率|95% 区间|新队双上|V1 双上|新队平均得分|
|---|---:|---:|---:|---:|---:|---:|
|[V2](http://127.0.0.1:8765/?id=MAPPO-STUDY-001-V2-V1)|819|49.22%|47.00%–51.32%|373|370|−0.0038|
|[V3](http://127.0.0.1:8765/?id=MAPPO-STUDY-001-V3-V1)|1,306|78.49%|76.68%–80.47%|824|94|+0.5216|
|[V4](http://127.0.0.1:8765/?id=MAPPO-STUDY-001-V4-V1)|1,285|77.22%|75.24%–79.09%|741|126|+0.4643|

直接对 V1 时，V3 在 2,860 次走完机会中放弃了 6 次，其中拿头游和双上各 2 次。V4 在 2,723 次机会中放弃了 9 次，其中 5 次能拿头游、3 次能双上。实战中两队遇到的局面分布不同。下表另用事先保留的相同局面进行比较。

[V3 和 V4 的直接比赛](http://127.0.0.1:8765/?id=MAPPO-STUDY-001-V4-V3)又换了一批发牌。V3 赢了 900 / 1,664 局，胜率 54.09%（95% 区间 51.98%–56.19%），双上 387 比 301，平均得分 +0.0767。对规则 AI 的胜率差为 V3 领先 1.50 个百分点，差值区间 −0.06 至 +3.13 个百分点。直接交手和打固定对手应分别解读。综合本次成绩，优先推荐 V3。未切换出牌助手。

### 相同残局复算

用 CHECK-ALL-001 中 MAPPO 座位打 3 到 A 的 1,689 个走完机会逐一重算。前两列统计在 766 次拿头游和 227 次双上机会中放弃走完的次数。第四列是[第 10881 局第 45 手](http://127.0.0.1:8765/?id=SCALE-001&game=10881&turn=44&seat=A)的三带对策略概率。第五列是[第 55 局第 71 手](http://127.0.0.1:8765/?id=DECAY-MAPPO-001&game=55&turn=70&seat=B)压过队友的 K、打出最后一张大王的概率。两个例局单独测量。

|版本|放弃头游|放弃双上|全部未走完次数|AAA22 走完概率|大王走完概率|
|---|---:|---:|---:|---:|---:|
|V1|27|3|41|0.1013%|24.2490%|
|V2|35|1|48|0.0039%|0.1815%|
|V3|0|0|0|99.9943%|>99.9999%|
|V4|0|0|1|99.9997%|99.9965%|

V4 唯一一次未走完出现在 [CHECK-ALL-001 第 387 局第 75 手](http://127.0.0.1:8765/?id=CHECK-ALL-001&game=387&turn=74&seat=C)。D 已头游，C 剩三张 2 和一对小王。V4 重算给三张 2 的概率为 75.85%，给三带对 24.15%。链接展示历史对局，表格展示各版在同一局面的重新推理结果。一次决策可能影响队友名次，仅看未走完次数不能确定团队得分高低。

完整[实验数据和逐手复核摘要](evidence/mappo-remaining.json)包含四个版本的训练记录、分阶段胜率、两手例局的动作分布、配对区间和各场对战的走完统计。用保存的模型逐局重建策略可见输入，检查四场直接对战中 566,183 次动作是否合法、是否达到对应模型最高分，并重算轮次、剩牌、名次和团队得分。另复算四版共 5,292 条训练样本。56 项 Python 测试、4 项 Rust 测试、Ruff、Clippy 及 JavaScript 语法检查通过。已用本机 Chrome 检查训练进度、指标、移动端同牌对照表、四组新对局回放和三手例局的定位。

以下是额外对战和历史局面复算命令。训练权重和本机原始回放保存在 experiments 下。

```bash
python -m guandan.duel --agent-a experiments/MAPPO-V4-001/actor.pt --agent-b experiments/MAPPO-V3-001/actor.pt --names V4 V3 --level all --games 1664 --seed 1005400000 --out experiments/MAPPO-STUDY-001-V4-V3
python -m scripts.audit_duel experiments/MAPPO-STUDY-001-V4-V3 --actors experiments/MAPPO-V4-001/actor.pt experiments/MAPPO-V3-001/actor.pt
python -m scripts.compare_finishes experiments/CHECK-ALL-001 --team MAPPO --actors experiments/MAPPO-SCRATCH-001/actor.pt experiments/MAPPO-V2-001/actor.pt experiments/MAPPO-V3-001/actor.pt experiments/MAPPO-V4-001/actor.pt
python -m guandan.compare --experiment experiments/SCALE-001 --game 10881 --history-end 44 --actors experiments/MAPPO-SCRATCH-001/actor.pt experiments/MAPPO-V2-001/actor.pt experiments/MAPPO-V3-001/actor.pt experiments/MAPPO-V4-001/actor.pt
```

## 下一次会话

1. **优先查贪心退步。** 在新的独立种子上按相同有效样本和墙钟预算复核 EXP-006 的主动过牌率、PASS 与最强非 PASS 分差、对手或队友领出差别。按概率采样和贪心分开报告。固定基线、奖励、信息边界，无需先改规则。当前 32 发牌组不足以证明棋力提升。
2. **已实现未充分验证。** CUDA 尚未在本机运行。50 万间隔仅以缩短阈值验证，控制批次大小的测试已覆盖不等长梯度累积，未人为耗尽设备内存。采集器目前只收完局，截断的 GAE 只做算术测试。持续性能只到 32 轮。若要启动预计数小时或收费的实验，先提交配置、耗时依据和成本给负责人批准。
3. **待实现或待决策。** 优先评估 MPS 动态形状分桶和更紧凑的跨语言数组。未启用 KV 缓存、混合精度、动作剪枝或额外奖励。整场升级、进贡、还贡留待后续规则版本。
4. **协作状态。** 初始仓库无远端。GitHub Issue、PR、Claude GitHub Actions 审查均未执行。配置远端后再由协调者关联 Issue、推送与请求审查，不自动合并。
