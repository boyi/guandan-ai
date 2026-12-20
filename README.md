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

## DMC 和 MAPPO 对战

本机可直接打开[比赛成绩与逐局回放](http://127.0.0.1:8765/?id=DUEL-001)。点击某一组的两局，或在牌桌上点“同牌换边”。A、C 是搭档，B、D 是搭档，牌桌上方显示座位对应的模型。切到正在出牌的 DMC 座位，可以看到它给候选动作估出的团队得分。切换到其他座位时隐藏这组估值。

下面的命令会新建训练和比赛目录。使用已有模型只需运行第二条。将 SCALE-001 路径换成本地的 MAPPO 权重即可更换对手。

```bash
python -m guandan.train --config configs/dmc.yaml --out experiments/DMC-NEW --target-samples 2408853
python -m guandan.duel --agent-a experiments/DMC-NEW/actor.pt --agent-b experiments/SCALE-001/actor.pt --names DMC MAPPO --games 512 --seed 1000030000 --out experiments/DUEL-NEW
python -m guandan.compare --experiment experiments/DUEL-NEW --game 1 --history-end 0 --actors experiments/DMC-NEW/actor.pt --q-values
```

训练在达到累计决策目标的轮末或轮数上限时结束，恢复训练时可重新指定目标。`duel` 采用贪心出牌，含每一局的真实回放与分组胜率区间。回放链接可指定局号、从 0 开始的动作下标和座位，例如[第二局 B 的第 1 次决策](http://127.0.0.1:8765/?id=DUEL-001&game=2&turn=1&seat=B)。`compare --q-values` 返回全部合法动作的 DMC 估值。省略该参数则返回训练时的采样概率。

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
