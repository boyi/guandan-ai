# 数据契约 v1

## 掼蛋接口

`guandan.envs.guandan_env.GuandanEnv` 提供 reset(seed, level, first)、current_player、get_observation、get_global_state、get_legal_actions、step、is_terminal、get_rewards、get_result。座位 0..3 为 A..D。step 接受本手稳定 ID，返回是否终局。终局当前玩家为 None，双上结果只列前两席，余者并列末位。Rust Batch 接收种子及先手数组，每次 views 返回一批 JSON 编码的快照数组，step 接收整批整数索引。结束桌传 -1。索引必须在本次枚举的范围内，单桌接口拒绝非法 ID。跨语言层尚有 JSON 编解码成本。

每种牌两张，手牌和累计出牌各 54 个计数。ID 0..51 为点数 2..14 逐点展开的梅花、方块、红心、黑桃，52 和 53 为小王和大王。动作为 `类型:比较强度:排序的实牌编号:配牌目标点数`，两列列表用逗号分隔。相同目标的同花配牌花色由其余牌唯一确定。0..10 顺序对应过牌、单、对、三、三带对、顺子、三连对、三同连张、炸弹、同花顺、四王。普通级牌强度 15，小王 16，大王 17。顺序牌型按最高自然点。过牌 ID 为 `0:0::`。候选按结构元组排序，不作数量限制。七张牌动作 ID 直接使用字符串 1 和 2。

## 训练记录

每局共享一个按顺序追加的公开事件数组。每个事件有绝对 player、action_id、行动后四个 left。牌手的私有记录按 (game_id, player_id) 组成独立轨迹。游戏、座位内 step、iteration 和批次编号从 1 开始，player_id、policy_version、history_end 和 action_index 从 0 开始。history_end 是行动前事件总数。history[:history_end] 是可见前缀。

PPO 每条样本保存 team_id、observation、global_state、legal_actions、action_index、action_id、old_log_prob、old_value、reward、terminated、truncated。后处理增加 next_old_value、td_error、next_gae、raw_advantage、normalized_advantage、advantage、value_target、advantage_mean、advantage_scale。首批旧记录可能没有最后两项。

每轮保存首局的事件和各可训练座位前三次决策的 start、before、after、end。before 和 after 取首个 Epoch 该样本所在批次。早停尚未访问时缺失。旧实验曾只取首局前 12 条。sample 字段不复制事件流。batch 含实际均值、裁剪前梯度范数、批量和单条贡献。CLI 检查时重发牌，按事件重放，核对每步剩余张数、观察、全局状态、候选 ID 顺序和选择。未保存样本不可恢复旧更新。

DMC 在内存中使用 old_q 和 return，按局结算。每轮首局的 replay.jsonl 中，q_values 用从零开始的手数索引到一组动作 ID 和出牌时的 Q。该字段独立于 history，可能包含手牌信息，只在对应座位和全知视角显示。DMC 使用 metrics.jsonl 中的 dmc 字段记录损失等指标，省略 PPO 更新快照。

## 实验目录

* config.yaml、metadata.json 记录生效配置、Git、硬件可用性、选用设备、版本、时间和成员。metrics.jsonl 每行一轮，replay.jsonl 每行一局，samples.jsonl 每行一次被追踪的决策。tb/ 为 TensorBoard 事件。
* initial.pt 和 actor.pt 只含推理权重及配置。checkpoint.pt 原子替换，另存模型与 Adam 状态、随机数、轮次、局数、有效决策及模型池引用。PPO 有两套模型与优化器，DMC 只有一套。迁移实验时需一并保留所引用快照并处理绝对路径。只加载自己生成或可信的 PyTorch 文件。
* probe.json 对齐固定开局的初始、训练后概率。evaluation.json 含精确 DP 或配对对战。report.md 是摘要。网页仅读 JSON、JSONL、YAML，不反序列化模型。
* 独立比赛目录以 config.yaml 中的 duel 字段标识两队，evaluation.json 记录第一队视角的配对收益。replay.jsonl 保留全部对局，相邻两局同牌换边。team 为 0 表示第一队坐 A、C，为 1 表示第一队坐 B、D。
