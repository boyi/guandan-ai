# 掼蛋 AI 实验室

可在本机训练、复盘和复算的单副掼蛋实验平台。先用七张牌验证更新，再用相同的 GAE 和 PPO 代码训练四人两队的策略。规则与并行发牌使用 Rust，策略和独立价值网络使用 PyTorch。

**建议从第 5 手开始。** [真实样本](docs/examples/EXP-006/samples.jsonl)中 D 出五张 5，A 在过牌与五张 7 之间选了过牌。采样时的概率是 50.0253%，第 11 批更新后为 50.2384%，整轮结束为 51.9589%。[逐项演算与实测报告](docs/EXPERIMENTS.md)解释了这条样本和整批梯度的关系。该模型贪心出牌有明显退步，保留它用于分析。

## 从 macOS 新环境开始

本机实测 Apple M3、24 GiB，原生 arm64 Python 3.11.18，Rust 1.89.0，PyTorch 2.5.1。以下命令均从仓库根目录执行。需要 Xcode Command Line Tools、Python 3.11 和带 Cargo 的 Rust。尚未安装时可用 `xcode-select --install` 及 Homebrew 的 `brew install python@3.11 rust`。已装 rustup 时直接使用 stable 工具链。

```bash
python3.11 -m venv .env311
source .env311/bin/activate
python -m pip install -r requirements-macos.txt
python -m pytest -q tests/test_take.py
python -m guandan.train --config configs/take_cards.yaml --out experiments/TAKE
cat experiments/TAKE/report.md
python -m guandan.inspect_sample --experiment TAKE --game 1 --player 0 --step 1
```

七张牌无需编译 Rust。每次新实验使用新目录，省略 --out 会自动生成时间戳目录。已有本机环境只需 `source .env311/bin/activate`。安装清单锁定本机依赖，其他平台可按 pyproject.toml 的顶层依赖安装。构建脚本在 macOS 为链接器加上 -fixup_chains，解决本机默认链接产生的 LINKEDIT 对齐错误。

```bash
sh scripts/build.sh
cargo test --release --manifest-path engine/Cargo.toml --lib
python -m pytest -q
python -m guandan.inspect_sample --experiment docs/examples/EXP-006 --game 1 --player 0 --step 2
python -m guandan.dashboard --root docs/examples
```

打开[第 1 局第 5 手](http://127.0.0.1:8765/?id=EXP-006&turn=4)。切换座位 A，点击“复算此步 PPO”，展开公开历史，核对 GAE、概率比、两个乘积、批次均值与合法候选。也可[直接打开样本](http://127.0.0.1:8765/?id=EXP-006&turn=4&view=sample)。随代码保存的是一局完整回放和该手复算数据，其他未保存的决策显示空状态。Ctrl+C 停止服务器。

### 以一名 AI 的视角看牌

选中的座位固定在下方，正上方是队友，左边是上家，右边是下家。点击座位头像或选择视角即可原地换座。默认只看本人的出牌前手牌，金色抬起的牌是本手打出的实牌。桌心显示当前动作，三家座位旁显示本圈最近一次公开动作。“全知视角”会额外展开其他三家的手牌。

用左右方向键逐手回放，也可以点击“播放”或直接跳到所选座位的下一手。链接中的 turn 从 0 开始，例如[从 B 看第 5 手](http://127.0.0.1:8765/?id=EXP-006&turn=4&seat=B)。

## 新训练、恢复与复盘

```bash
python -m guandan.train --config configs/mlp_ppo.yaml --out experiments/MLP
python -m guandan.train --config configs/transformer_short.yaml --out experiments/SHORT
python -m guandan.train --resume experiments/SHORT/checkpoint.pt --rounds 1
python -m guandan.inspect_sample --experiment SHORT --game 1 --player 0 --step 2 --iteration 1
python -m guandan.compare --experiment experiments/SHORT --game 1 --history-end 4 --actors experiments/SHORT/initial.pt experiments/SHORT/actor.pt experiments/MLP/actor.pt
python -m guandan.dashboard
```

默认网页只绑定 [127.0.0.1:8765](http://127.0.0.1:8765)，读取 experiments/。在“实验对比”选择另一版，核对预算和固定发牌的动作分布。TensorBoard 可在另一终端激活虚拟环境后运行 `tensorboard --logdir experiments --host 127.0.0.1`。重启训练应使用完整 checkpoint.pt，--rounds 表示追加轮数，默认追加 1 轮。actor.pt 用于部署、比较与评估。只加载可信权重。大型实验与虚拟环境不进入 Git。

|配置|用途|
|---|---|
|take_cards.yaml|七张牌 24 轮与精确解|
|mlp_ppo.yaml|MLP 和局部 Critic，对随机玩家，可把 opponent 改为 rule|
|self_play.yaml|共享策略与模型池调度，缺少的模型份额回流当前版本|
|mappo.yaml|同一 MLP 换集中式 Critic|
|transformer_short.yaml|4 层、128 维，8 桌短训练|
|transformer_mappo.yaml|64 桌、4 个 Rust 线程，每轮至少 16384 个有效决策|
|pool_short.yaml|仅为测试将快照间隔从 50 万缩为 1000|
|dmc.yaml|深度蒙特卡洛，使用 MLP 估计每个动作的团队收益，按局结算|

默认使用 float32。device 支持 auto、cpu、mps、cuda。根据 [M3 实测](docs/EXPERIMENTS.md)，auto 优先 CUDA，无 CUDA 时用 CPU，显式 mps 可复测。未验证 CUDA。完整局有超额采样，固定对战才用于判断棋力。

## 训练 2 到 A 的全部级牌

`configs/transformer_mappo.yaml` 和 `configs/dmc.yaml` 默认使用 `level: all`。每桌按累计局号轮换级牌，跨轮次、断点恢复都接着轮换。只练某一级可指定 `--level Q`。各局独立结算，不含整场升级、进贡和还贡。先在激活的虚拟环境中运行 `sh scripts/build.sh` 更新 Rust 扩展。

本机的 [MAPPO 分级评估](http://127.0.0.1:8765/?id=MAPPO-ALL-001&view=evaluation)、[DMC 分级评估](http://127.0.0.1:8765/?id=DMC-ALL-001&view=evaluation)和[全级牌比赛](http://127.0.0.1:8765/?id=DUEL-ALL-001)可以直接查看。下面是从打 2 的旧检查点复现实验的命令。新目录应当不存在。目标是累计决策数，达到目标后在轮末停止。更改级牌时要指定新目录，保留旧实验。

```bash
python -m guandan.train --resume experiments/SCALE-001/checkpoint.pt --out experiments/MAPPO-ALL-001 --level all --rounds 20 --target-samples 2668853 --evaluation-games 416
python -m guandan.train --resume experiments/DMC-001/checkpoint.pt --out experiments/DMC-ALL-001 --level all --rounds 20 --target-samples 2672044 --evaluation-games 416
python -m guandan.duel --agent-a experiments/DMC-ALL-001/actor.pt --agent-b experiments/MAPPO-ALL-001/actor.pt --names DMC MAPPO --level all --games 416 --seed 1001200000 --out experiments/DUEL-ALL-001
```

概览的“级牌覆盖”分列本次与累计采样量。模型评估的“分级牌表现”提供同牌换边后的分级统计。在下方“固定开局”切换级牌，能看同一手牌在续训前后的动作概率。训练结束时，全级牌评估局数向上补齐到 26 的倍数。独立评估或比赛请显式传 `--level all`，默认仍为打 2。每 26 局能覆盖一轮全部级牌。可用下面的命令对两个模型各自的续训前后版本再测一批新牌。

```bash
for run in MAPPO-ALL-001 DMC-ALL-001; do
  python -m guandan.evaluate --agent-a experiments/$run/actor.pt --agent-b experiments/$run/initial.pt --level all --games 1664 --seed 1001100000
  python -m guandan.evaluate --agent-a experiments/$run/actor.pt --agent-b experiments/$run/initial.pt --level 2 --games 1024 --seed 1001300000
done
```

## 给 Skydive 的出牌助手

在虚拟环境中运行 `python -m guandan.assist_server`，打开[出牌助手](http://127.0.0.1:8766/)。点击“复制 Skydive 指令”，把[操作说明](guandan/web/advisor/skydive.txt)交给同一台 Mac 的浏览器助手。

出牌助手从打 2 到打 A 统一使用 [MAPPO-SCRATCH-001](http://127.0.0.1:8765/?id=MAPPO-SCRATCH-001&view=evaluation)。启动时只加载 `experiments/MAPPO-SCRATCH-001/actor.pt`，缺少该文件时启动失败。更换权重后需重启服务。可在[服务状态](http://127.0.0.1:8766/api/health)和每次建议的 `version` 字段核对版本。

每次提交一份完整 JSON，级牌用 level，本人当前实牌按从左到右写入 hand。history 从开局起包含四家按时间顺序的出牌和过牌。每次从记录重建状态，无需输入对手手牌、剩牌数和当前牌权。示例可以直接在页面试用。

```json
{
  "level": "2",
  "hand": "3S 3H 3D 4C 4D 5H 6H 7H 8H 9D 10C 10D JS JD QH QS KS KC KH AC AD 2S 2H BJ RJ",
  "history": ["上家:8S 8D", "我:9S 9H", "下家:过", "队友:过", "上家:10S 10H"]
}
```

开局由我首出时 history 为空数组。配牌有歧义时把那一手写成 `{"player":"上家","cards":"2H KS","kind":"对子","wild":["K"]}`。页面的 `#result-json` 给出本局级牌，以及出牌 play、过牌 pass 或暂停 stop。positions 从 1 开始，按输入顺序计数。出牌前核对级牌、实牌和配牌声明。若打 Q，就填 `"level":"Q"`，此时红心 Q 是配牌。

本机接口为 `POST /api/recommend`，请求类型为 application/json。可省略 model。旧请求中的 `"model":"dmc"` 会得到提示并使用同一份 MAPPO 权重。仅有当前信息时可省略 history，提供 `"remaining":[5,8,8,9]`（自己、下家、队友、上家）和 `"top":{"player":"上家","cards":"KS KC"}`（领出为 null）。如有完整累计已出实牌，可填 played，须包含桌面目标。中途省略 history 时模型使用空历史和当前可见信息，页面会提示，建议的可靠性可能降低。服务仅绑定本机，不存储局面，不操作游戏。

## DMC 和 MAPPO 对战

本机可直接打开[比赛成绩与逐局回放](http://127.0.0.1:8765/?id=DUEL-001)。点击某一组的两局，或在牌桌上点“同牌换边”。A、C 是搭档，B、D 是搭档，牌桌上方显示座位对应的模型。切到正在出牌的 DMC 座位，可以看到它给候选动作估出的团队得分。切换到其他座位时隐藏这组估值。

下面的命令会新建训练和比赛目录。使用已有模型只需运行第二条。将 SCALE-001 路径换成本地的 MAPPO 权重即可更换对手。

```bash
python -m guandan.train --config configs/dmc.yaml --out experiments/DMC-NEW --level 2 --target-samples 2408853
python -m guandan.duel --agent-a experiments/DMC-NEW/actor.pt --agent-b experiments/SCALE-001/actor.pt --names DMC MAPPO --games 512 --seed 1000030000 --out experiments/DUEL-NEW
python -m guandan.compare --experiment experiments/DUEL-NEW --game 1 --history-end 0 --actors experiments/DMC-NEW/actor.pt --q-values
```

训练在达到累计决策目标的轮末或轮数上限时结束，恢复训练时可重新指定目标。`duel` 采用贪心出牌，含每一局的真实回放与分组胜率区间。回放链接可指定局号、从 0 开始的动作下标和座位，例如[第二局 B 的第 1 次决策](http://127.0.0.1:8765/?id=DUEL-001&game=2&turn=1&seat=B)。`compare --q-values` 返回全部合法动作的 DMC 估值。省略该参数则返回训练时的采样概率。

## MAPPO 学习率和剩牌特征

V1 为已有的 MAPPO-SCRATCH-001。V2 仅降低策略学习率，V3 仅增加出牌后的剩牌特征，V4 同时使用两项改动。每组从零开始，首个达到 240 万次决策的完整轮结束后自动评估。会使用本机 CPU，三组训练需数小时。训练前请按上面的步骤重新编译 Rust 扩展。以下命令需要新的输出目录。

```bash
python -u -m scripts.mappo_experiment --version 2 --out experiments/MAPPO-V2-001
python -u -m scripts.mappo_experiment --version 3 --out experiments/MAPPO-V3-001
python -u -m scripts.mappo_experiment --version 4 --out experiments/MAPPO-V4-001
python -u -m scripts.compare_mappo --runs experiments/MAPPO-SCRATCH-001 experiments/MAPPO-V2-001 experiments/MAPPO-V3-001 experiments/MAPPO-V4-001 --out experiments/MAPPO-STUDY-001
```

如果本机尚无 V1，可先用同一入口运行 `--version 1 --out experiments/MAPPO-SCRATCH-001`。查看 [V2 更新指标](http://127.0.0.1:8765/?id=MAPPO-V2-001&view=metrics)、[V3 剩牌实验](http://127.0.0.1:8765/?id=MAPPO-V3-001) 和 [V4 组合实验](http://127.0.0.1:8765/?id=MAPPO-V4-001)。本地看板可刷新进度，PPO 指标中按轮查看策略和价值学习率、KL 触发的提前停止和有效 Epoch。评估结果为研究目录的 `summary.json`，同级目录 `MAPPO-STUDY-001-V2-V1` 等保存换边交手的回放。

## DMC 递减参数对照

打开[同牌对照](http://127.0.0.1:8765/?id=DMC-DECAY-001&view=evaluation)比较固定参数和递减参数的 DMC。两版各自对规则 AI 打同一批牌，胜率差按发牌组配对计算。切到“DMC 指标”可以查看每轮学习率和探索率。[直接交手回放](http://127.0.0.1:8765/?id=DUEL-DECAY-001)使用另一批牌。

以下命令用于复现，训练和比赛均写入新目录。已有模型可以只运行中间两条评估命令。第一批为独立复测，第二批沿用之前查看学习曲线时的固定发牌，用于比较不同阶段。把两条评估的 JSON 行依次放入实验目录下的 `diagnostic.jsonl` 即可在看板中查看。

```bash
python -m guandan.train --config configs/dmc_decay.yaml --out experiments/DMC-DECAY-001 --target-samples 2400000
python -m scripts.compare_dmc experiments/DMC-SCRATCH-001 experiments/DMC-DECAY-001 --games 3328 --seed 1004100000
python -m scripts.compare_dmc experiments/DMC-SCRATCH-001 experiments/DMC-DECAY-001 --curve --games 1664 --seed 1003400000
python -m guandan.duel --agent-a experiments/DMC-DECAY-001/actor.pt --agent-b experiments/DMC-SCRATCH-001/actor.pt --names 递减版 固定版 --games 1664 --level all --seed 1004200000 --out experiments/DUEL-DECAY-001
```

## 评估与性能

```bash
python -m guandan.evaluate --agent-a experiments/SHORT/actor.pt --agent-b rule --games 64
python -m guandan.evaluate --agent-a experiments/SHORT/actor.pt --agent-b experiments/MLP/actor.pt --games 64 --sample
python -m scripts.evaluate_deals experiments/SHORT 64 > experiments/SHORT/diagnostic.jsonl
python -m guandan.benchmark.engine
python -m guandan.benchmark.engine --games 2000 --workers 2 4 6 8
python -m guandan.benchmark.inference --devices cpu mps
python -m guandan.benchmark.training --config configs/transformer_mappo.yaml --rounds 1
```

对战双方可填 random、rule、独立训练模型或历史快照路径。场次必须为偶数，固定发牌交换双方，默认贪心，--sample 按概率选牌。附加诊断会在模型评估页显示主动过牌率。浏览器联动验收使用本机 Chrome 和可选依赖 playwright==1.51.0，运行 `python -m scripts.check_dashboard EXP-006`，本机保留 EXP-001、EXP-004 和 EXP-006 验收实验。

[架构](docs/ARCHITECTURE.md) · [规则](docs/GAME_RULES.md) · [数据契约](docs/DATA_CONTRACTS.md) · [模型](docs/MODEL_DESIGN.md) · [算法](docs/TRAINING_ALGORITHM.md) · [实测记录](docs/EXPERIMENTS.md) · [决策](docs/DECISIONS.md) · [续做路线](docs/ROADMAP.md)
