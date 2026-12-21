const $ = s => document.querySelector(s)
const body = $('#body')
const esc = s => String(s ?? '—').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const fmt = (v,n=4) => Number.isFinite(v) ? v.toFixed(n) : '—'
const pct = (v,n=1) => Number.isFinite(v) ? fmt(v*100,n)+'%' : '—'
const delta = v => `<span class="${v>0?'positive':'negative'}">${v>0?'+':''}${fmt(v,7)}</span>`
const options = (values,cur) => values.map(([k,t])=>`<option value="${esc(k)}" ${String(k)===String(cur)?'selected':''}>${esc(t)}</option>`).join('')
const panel = (name,content) => `<div class="box"><h2>${name}</h2>${content}</div>`
const stats = pairs => `<div class="stats">${pairs.map(([k,v])=>`<div class="stat"><small>${k}</small><b>${v}</b></div>`).join('')}</div>`
const empty = (message='此实验未保存相关数据')=>`<p>${message}</p>`
function table(labels,rows,selected=-1){
  if(!rows.length) return empty()
  const head=labels.map(k=>`<th>${k}</th>`).join('')
  return `<div class="scroll"><table><thead><tr>${head}</tr></thead><tbody>${rows.map((row,i)=>`<tr class="${i===selected?'mark':''}">${row.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
}
function chart(name,values,other=[],digits=3) {
  const both=[...values,...other].filter(Number.isFinite)
  if(!both.length) return panel(name,empty())
  const max=Math.max(...both), min=Math.min(...both), n=Math.max(values.length,other.length)
  const line=(arr,color)=>{
    const points=arr.map((x,i)=>[4+492*i/Math.max(n-1,1),120-108*(x-min)/(max-min||1)])
    if(!points.length)return ''
    return `<polyline points="${points.map(p=>p.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="2.5" vector-effect="non-scaling-stroke"/><circle cx="${points.at(-1)[0]}" cy="${points.at(-1)[1]}" r="4" fill="${color}"/>`
  }
  return panel(name,`<div class="line"><b class="positive">${fmt(values.at(-1),digits)}</b><b class="negative">${other.length?fmt(other.at(-1),digits):''}</b><small>${fmt(min,digits)} – ${fmt(max,digits)}</small></div>
    <svg class="chart" viewBox="0 0 500 130" preserveAspectRatio="none">${line(values,'#12816a')}${line(other,'#c16b32')}</svg>
    <div class="line muted"><small>第 1 轮</small><small>第 ${n} 轮</small></div>`)
}
const pages=['实验概览','PPO 指标','对局回放','样本复算','模型评估','实验对比']
const icons=['◫','⌁','♤','∑','◎','⇄']
let runs=[], id, data, page=0, index=0, turn=0, seat='0', anchor=0, timer=null, samples=[], compareId, round, request=0
const fetchJSON=async url=>{const r=await fetch(url);if(!r.ok)throw new Error('暂时无法加载实验');return r.json()}
const loadData = name => fetchJSON('/data?id='+encodeURIComponent(name))
const game = ()=>data.replay[index]
const isDmc = d=>d.config?.algorithm==='dmc'
const duelTeams = ()=>data.config?.duel
const criticLabel = d=>isDmc(d)?'DMC · 动作价值':esc(d.config.critic.architecture)
const trace = ()=>samples.find(t=>t.sample.history_end===turn)
const names='ABCD'
const ranks=['','','2','3','4','5','6','7','8','9','10','J','Q','K','A']
const kinds=['过牌','单张','对子','三张','三带对','顺子','三连对','三同连张','炸弹','同花顺','四王']
function card(c){return c>=52?['小王','大王'][c-52]:ranks[2+Math.floor(c/4)]+'♣♦♥♠'[c%4]}
function action(key){
  if(!key)return '—'
  if(!key.includes(':'))return '取 '+esc(key)+' 张'
  const [kind,power,raw,wild]=key.split(':')
  const list=raw?raw.split(',').map(Number).map(card).join(' '):''
  const sub=wild?' · 配 '+wild.split(',').map(r=>ranks[r]).join(' '):''
  return `${kinds[kind]} ${list}${sub}`
}
function hand(counts) {
  return counts.map((n,c)=>`<span class="card ${c===53||c%4===1||c%4===2?'red':''}">${card(c)}</span>`.repeat(n)).join('')
}
function levelCoverage(){
  if(!data.metadata.by_level)return ''
  const levels=Object.entries(data.metadata.by_level)
  if(levels.length<2)return ''
  const rows=levels.map(([rank,total])=>{
    const parts=data.metrics.map(r=>r.rollout.by_level?.[rank])
    const sum=k=>parts.reduce((a,r)=>a+(r?.[k]||0),0).toLocaleString()
    return [ranks[rank], '♥ '+ranks[rank], sum('games'), sum('samples'), total.games.toLocaleString(),total.samples.toLocaleString()]
  })
  return panel('级牌覆盖 · '+rows.length+' / 13',table(['级牌','配牌','本次对局','本次采样决策','累计对局','累计采样决策'],rows)+
    empty('本次按此实验的采样记录统计，累计含续训前的历史样本。'))
}
function levelResults(ev){
  const scores=ev.at(-1)?.by_level
  if(!scores||Object.keys(scores).length<2)return ''
  const teams=duelTeams()?.map(esc)
  const title=teams?teams[0]+' 对 '+teams[1]:'最终版对起始版'
  const columns=['级牌','每项局数',title+' · 胜率','平均得分','双上局数']
  if(!teams)columns.push('起始版对规则','最终版对规则')
  const extra=data.diagnostic.find(r=>r.level==='all'&&r.by_level&&r.policy==='greedy'&&r.a===ev.at(-1).a&&r.b===ev.at(-1).b&&r.seed!==ev.at(-1).seed)
  if(extra)columns.push('另批发牌 · 胜局 / 局数','另批胜率')
  const rows=Object.entries(scores).map(([k,s])=>{
    const cells=[ranks[k],s.games,pct(s.win_rate,2),fmt(s.reward,3),s.doubles]
    if(!teams)cells.push(pct(ev[2]?.by_level?.[k]?.win_rate),pct(ev[3]?.by_level?.[k]?.win_rate))
    if(extra){
      const more=extra.by_level[k]
      cells.push(more?more.wins+' / '+more.games:'—',pct(more?.win_rate,2))
    }
    return cells
  })
  return panel('分级牌表现',table(columns,rows)+empty('各级牌使用不同发牌，同一副牌交换双方。单级牌样本较少，请结合总胜率和区间判断。'))
}
function overview(){
  if(duelTeams())return scoreboard()
  const m=data.metadata, all=data.metrics, last=all.at(-1), perf=last?.performance
  if(!last)return empty('等待第一轮完成')
  const cfg=data.config
  const budget=Number(m.target_samples)
  const progress=budget?panel('训练进度 · '+pct(Math.min(1,last.samples/budget)),`<progress max="${budget}" value="${Math.min(budget,last.samples)}" style="width:100%;accent-color:#12816a"></progress><p>目标 ${budget.toLocaleString()} 次决策，整轮结束时保存。达到目标后还需完成评估。</p>`):''
  return `<div class="line"><div class="row"><span class="tag">${m.finished?'已完成':'已记录进度'}</span><strong>${esc(cfg.actor.architecture)} · ${criticLabel(data)}</strong></div><small>最近保存 ${esc(m.last_save?.slice(0,19).replace('T',' '))}</small></div>`+
    stats([['累计有效决策',last.samples.toLocaleString()],['完成轮次',last.iteration],['决策 / 秒',fmt(perf.decisions_s,1)],['峰值内存 · MiB',fmt(perf.max_rss/1048576,1)]])+
    progress+
    `<div class="grid">${chart('端到端吞吐 · 决策 / 秒',all.map(r=>r.performance.decisions_s),[],1)}${chart('采样队伍平均收益',all.map(r=>r.rollout.reward))}</div>`+
    panel('本轮采样与优化',table(['对局','决策','非法','采样 / s',isDmc(data)?'回报 / s':'GAE / s','更新 / s','设备','MPS / MiB'],[[last.rollout.games,last.new,last.rollout.illegal,fmt(perf.rollout_s),fmt(perf.returns_s??perf.gae_s),fmt(perf.update_s),esc(m.device),fmt(perf.mps_bytes/1048576,2)]]))+
    levelCoverage()+panel('运行环境',`<p>${esc(m.platform)} · Python ${esc(m.python)} · PyTorch ${esc(m.deps.torch)}</p><p>${esc(m.rules)} · 种子 ${m.seed} · 参数量 ${m.parameters.map(n=>n.toLocaleString()).join(' / ')}</p><p>采样统计按对局计算。固定对手结果见模型评估。</p><button class="primary" data-page="2">打开对局回放 →</button>`)
}
function metrics(){
  const rows=data.metrics,r=rows[round]
  if(!r)return empty()
  if(isDmc(data)){
    const pairs=[['Q 均方误差','q_loss'],['梯度范数','grad_norm'],['采样 Q 均值','mean_q'],['实际团队回报均值','mean_return']]
    const rates=[['学习率','actor_lr',7],['探索概率','epsilon',4]]
    return `<div class="row">对齐轮次 <select id="round">${options(rows.map((v,i)=>[i,'第 '+v.iteration+' 轮']),round)}</select>学习率 ${fmt(r.dmc.actor_lr,7)}　探索概率 ${pct(r.dmc.epsilon,2)}</div>`+
      stats(pairs.map(([k,f])=>[k,fmt(r.dmc[f],5)]))+
      `<div class="grid">${[...pairs,...rates].map(([k,f,digits=5])=>chart(k,rows.slice(0,round+1).map(x=>x.dmc[f]),[],digits)).join('')}</div>`+
      empty('每次出牌用本队终局得分训练。Q 表示预期团队得分，取值为 −1 到 +1。')
  }
  const pairs=[['近似 KL','kl'],['熵','entropy'],['超出区间比例','outside'],['实际平坦区比例','flat'],['策略损失','policy_loss'],['价值均方误差','critic_loss'],['Actor 梯度范数','actor_grad_norm'],['Critic 梯度范数','critic_grad_norm']]
  const prefix=rows.slice(0,round+1), limit=data.config.training.ppo_epochs
  const epochs=prefix.map(x=>x.ppo.optimized/x.new)
  const stop=r.ppo.early_stop
  return `<div class="row"><label>对齐轮次</label><select id="round">${options(rows.map((v,i)=>[i,'第 '+v.iteration+' 轮']),round)}</select><small>下方曲线截至该轮 · 按有效更新样本加权</small></div>`+
    stats(pairs.slice(0,4).map(([k,f])=>[k,fmt(r.ppo[f],6)]))+
    panel('策略更新',table(['剩牌特征','策略学习率','价值学习率','本轮有效 Epoch','本轮 KL 提前停止','累计提前停止轮数'],[[
      data.config.actor.remaining_hand?'开启':'关闭',fmt(r.ppo.actor_lr,7),fmt(r.ppo.critic_lr,7),fmt(epochs.at(-1),2)+' / '+esc(limit),
      stop?'第 '+esc(stop.batch)+' 批，KL '+fmt(stop.kl,5):'无',prefix.filter(x=>x.ppo.early_stop).length+' / '+prefix.length
    ]])+empty('有效 Epoch 等于已更新样本数除以本轮采样数。KL 超限的批次没有更新参数。'))+
    `<div class="grid">${chart('策略学习率',prefix.map(x=>x.ppo.actor_lr),[],7)}${chart('有效 Epoch',epochs,[],2)}${pairs.map(([k,f])=>chart(k,prefix.map(x=>x.ppo[f]),[],6)).join('')}</div>`+
    panel('本轮明细',table(['字段','数值'],Object.entries(r.ppo).map(([k,v])=>[esc(k),esc(JSON.stringify(v))])))
}
function scoreboard(){
  const teams=duelTeams().map(esc),r=data.evaluation[0],wins=Math.round(r.win_rate*r.games)
  const button=(i)=>`<button data-game="${i}">第 ${i+1} 局 · ${teams[data.replay[i].rewards[data.replay[i].team]>0?0:1]} 胜 →</button>`
  const pairs=r.paired_rewards.map(([a,b],i)=>[i+1,ranks[data.replay[2*i].level],r.seed+i,button(2*i),button(2*i+1),fmt(a+b,2)])
  return `<div class="line"><h2>${teams[0]}　${wins} ∶ ${r.games-wins}　${teams[1]}</h2><button class="primary" data-game="0">回放首局 →</button></div>`+
    stats([[teams[0]+' 胜率',pct(r.win_rate)],[teams[1]+' 胜率',pct(1-r.win_rate)],['双上局数',`${r.ranks.win2||0} ∶ ${r.ranks.loss2||0}`],['平均得分 · '+teams[0],fmt(r.reward,3)]])+
    `<p>贪心出牌 · ${data.config.level==='all'?'级牌轮换':'打 '+ranks[data.config.level]} · ${r.deals} 副牌，每副交换双方再打一次。${teams[0]} 胜率的 95% 区间为 ${r.win_ci95?.map(x=>pct(x)).join(' – ')||'样本不足'}。</p>`+
    panel('按发牌查看两局回放',table(['牌组','级牌','种子',teams[0]+' 坐 A/C',teams[0]+' 坐 B/D',teams[0]+' 两局得分'],pairs))
}
function gameControls(viewpoint=""){
  const teams=duelTeams(),g=game()
  const label=x=>(x.level?'打 '+ranks[x.level]+' · ':'')+(teams?`第 ${Math.ceil(x.game_id/2)} 组 · 第 ${x.game_id} 局`:`第 ${x.iteration} 轮 · 第 ${x.game_id} 局`)
  const jump=teams?`<button data-game="${index^1}">同牌换边 ⇄</button>`:isDmc(data)?'':
    `<select id="jump" aria-label="选择已存样本"><option value="">定位已存样本</option>${options(samples.map(({sample:s})=>[s.history_end,`第 ${s.history_end+1} 手 · ${names[s.player_id]} 的第 ${s.step} 次决策`]),turn)}</select>`
  const tag=teams?`A/C · ${esc(teams[g.team])}　B/D · ${esc(teams[1-g.team])}`:esc(data.metadata.rules)
  return `<div class="line"><div class="row"><select id="game" aria-label="选择对局">${options(data.replay.map((x,i)=>[i,label(x)]),index)}</select>${jump}${viewpoint}</div><span class="tag">${tag}</span></div>`
}
function unpack(key){
  const [kind, power, cards, wild] = key.split(':')
  return {kind:+kind, power:+power, cards:cards ? cards.split(',').map(Number) : [],
    wild:wild ? wild.split(',').map(Number) : []}
}

// The snapshot precedes the selected play. Only previous events reduce hands.
// A trick ends after every other live player passes, including after a finish.
function boardBefore(g, end){
  const hands=g.hands.map(h=>h.slice())
  const recent=Array(4).fill(null)
  const finished=[]
  let target=null, pending=0, wind=false
  for(let i=0;i<end;i++){
    const e=g.history[i]
    const play=unpack(e.action_id)
    recent[e.player]=play
    if(play.kind){
      for(const c of play.cards)hands[e.player][c]--
      if(e.left[e.player]===0)finished.push(e.player)
      target=e
      wind=false
      pending=e.left.filter((n,s)=>n>0 && s!==e.player).length
    }else if(--pending===0){
      wind=target.left[target.player]===0
      target=null
      recent.fill(null)
    }
  }
  return {hands, recent, target, wind, finished}
}

function face(c, raised=false){
  const joker=c>=52
  const red=c===53 || (!joker && (c%4===1||c%4===2))
  const rank=joker ? (c===53?'大':'小') : ranks[2+Math.floor(c/4)]
  return `<span class="face${red?' red':''}${raised?' raised':''}" data-card="${c}" aria-label="${card(c)}">
    <b>${rank}</b><i>${joker?'王':'♣♦♥♠'[c%4]}</i></span>`
}

function cardsInHand(counts, level, chosen=[]){
  const selected=chosen.slice()
  const cards=counts.flatMap((n,c)=>Array(n).fill(c))
  const group=c=>{
    if(c>=52)return 16+c-52
    const rank=Math.floor(c/4)+2
    return rank===level?15:rank
  }
  cards.sort((a,b)=>group(a)-group(b))
  return cards.map(c=>{
    const i=selected.indexOf(c)
    if(i!==-1)selected.splice(i,1)
    return face(c,i!==-1)
  }).join('')
}

function declaration(play){
  const k=play.kind
  const type=k===8?play.cards.length+' 张炸弹':kinds[k]
  return type+(play.wild.length?' · 配 '+play.wild.map(r=>ranks[r]).join('、'):'')
}

function playedCards(play){
  if(!play.kind)return '<span class="pass">过牌</span>'
  return `<div class="played-cards">${play.cards.map(c=>face(c)).join('')}</div>
    <span class="declaration">${declaration(play)}</span>`
}

const positions=['south','east','north','west']
const roles=['自己','下家','队友','上家']
function playerSpot(g,board,offset){
  const s=(anchor+offset)%4
  const active=g.history[turn]?.player===s
  const count=board.hands[s].reduce((a,b)=>a+b,0)
  const terminal=turn===g.history.length
  const place=(terminal?g.order:board.finished).indexOf(s)
  const last=board.recent[s]
  const showLast=last && !active && !terminal
  const hidden=offset && seat!=='all' && count>0
  const rank=terminal && place<0 ? '并列末位' : ['头游','二游','三游','末游'][place]
  const state=rank ? rank+(count?' · '+count+' 张':'') : '余 '+count+' 张'
  const current=active ? '<span class="acting">本手</span>' : ''
  const name=names[s]
  return `<div class="spot ${positions[offset]} ${offset%2?'rival':'ally'} ${active?'acting-now':''}" data-player="${name}">
    <button class="identity" data-seat="${s}" title="切换到 ${name} 的视角" aria-label="切换到 ${name} 的视角，${roles[offset]}，${state}">
      <span class="avatar">${name}</span>
      <span class="player-info"><strong>${roles[offset]}${current}</strong>
        <span class="remaining">${hidden?'<i class="hidden backs" aria-label="手牌不可见"></i>':''}${state}</span>
      </span>
    </button>
    ${showLast?`<div class="previous-play${board.target?.player===s?' to-beat':''}" aria-label="${name} 本圈上次动作">${playedCards(last)}</div>`:''}
  </div>`
}

function tableCenter(g,board){
  const e=g.history[turn]
  if(!e){
    const winners=g.order[0]%2===anchor%2
    return `<div class="center-play final"><small>本局结束</small><strong>${winners?'我方获胜':'对方获胜'}</strong>
      <div>${g.order.map(s=>names[s]).join(' → ')}${g.order.length===2?'<br>另两席并列末位':''}</div></div>`
  }
  const play=unpack(e.action_id)
  const target=board.target
  const context=target?`待压 · ${names[target.player]} 的 ${declaration(unpack(target.action_id))}`
    :board.wind?'接风领出':'自由领出'
  return `<div class="center-play" aria-live="polite">
    <div class="move-title">${names[e.player]}<span>·</span>${roles[(e.player-anchor+4)%4]}${play.kind?'出牌':''}</div>
    ${playedCards(play)}
    <div class="target">${context}</div>
  </div>`
}

function cardTable(g){
  const board=boardBefore(g,turn)
  const e=g.history[turn]
  const chosen=e?.player===anchor?unpack(e.action_id).cards:[]
  const rack=cardsInHand(board.hands[anchor],g.level,chosen)
  const others=seat==='all' ? panel('全知视角 · 其他三家手牌',[2,3,1].map(offset=>{
    const s=(anchor+offset)%4
    return `<div class="hand"><span class="seat">${names[s]} · ${roles[offset]}</span>${hand(board.hands[s])||'已出完'}</div>`
  }).join('')):''
  const table=`<section class="card-table" aria-label="以 ${names[anchor]} 为下方的四人牌桌">
    <div class="table-facts"><span>级牌 <b>${ranks[g.level]}</b></span><span>${e?'第 '+(turn+1)+' 手':'终局'}</span></div>
    <div class="table-mode">${seat==='all'?'全知 · 私牌公开':names[anchor]+' 视角'}<span>${e?'出牌前手牌':'剩余手牌'}</span></div>
    <div class="arena">
      ${[2,3,1,0].map(offset=>playerSpot(g,board,offset)).join('')}
      ${tableCenter(g,board)}
    </div>
    <div class="rack" aria-label="${names[anchor]} 的手牌">${rack||'<span>手牌已出完</span>'}</div>
  </section>`
  return {table,others}
}

function takeTable(g){
  const e=g.history[turn]
  return `<div class="felt"><h2>桌面剩余 ${turn?g.history[turn-1].left:7} 张</h2>
    ${e?names[e.player]+' · '+action(e.action_id):'取尽者 '+names[g.history.at(-1).player]}</div>`
}

function nextOwnTurn(){
  return game().history.findIndex((e,i)=>i>turn&&e.player===anchor)
}

function qPanel(g){
  const values=g.q_values?.[turn],e=g.history[turn]
  if(!values||!e||(seat!=='all'&&anchor!==e.player))return ''
  const keys=Object.keys(values)
  return panel(`${names[e.player]} · DMC 出牌估值`,
    table(['候选动作','预期团队得分 Q','选择'],keys.map(k=>[action(k),fmt(values[k],5),k===e.action_id?'已出':'']),keys.indexOf(e.action_id))+
    empty('按估值显示前五个候选和实际动作。Q 越高越好，范围为 −1 到 +1。'))
}

function replay(){
  const g=game()
  if(!g)return empty('暂无回放')
  const n=g.history.length
  const poker=!!g.hands
  const viewpoint=poker?`<select id="seat" aria-label="回放视角">
    ${options([...[0,1,2,3].map(i=>[i,names[i]+' 的视角']),['all','全知视角']],seat)}
    </select>`:''
  const own=poker?`<button id="own" ${nextOwnTurn()<0?'disabled':''}>${names[anchor]} 的下一手</button>`:''
  const events=g.history.slice(0,turn+1)
  const {table,others}=poker?cardTable(g):{table:takeTable(g),others:''}
  return gameControls(viewpoint)+table+
    `<div class="line transport">
      <div class="row">
        <button id="prev" ${turn?'':'disabled'} aria-label="上一步">← 上一步</button>
        <button id="play" ${turn===n?'disabled':''}>${timer?'Ⅱ 暂停':'▶ 播放'}</button>
        <button id="next" ${turn<n?'':'disabled'} aria-label="下一步">下一步 →</button>
        ${own}
      </div>
      ${duelTeams()||isDmc(data)?'':`<button class="primary" data-page="3" ${trace()?'':'disabled'}>${trace()?'复算此步 PPO →':'此步未保存更新'}</button>`}
    </div>
    <div class="row progress"><input aria-label="回放进度" type="range" min="0" max="${n}" value="${turn}" id="slider">
      <b>${turn===n?'终局':turn+1+' / '+n}</b></div>`+qPanel(g)+others+
    panel('公开出牌记录 · 点击定位',`<div class="tape">${events.map((h,i)=>`<button data-turn="${i}" class="${i===turn?'selected':''}">${i+1} · ${names[h.player]}<br>${action(h.action_id)}</button>`).join('')}</div>`)
}

function setSeat(value){
  seat=String(value)
  if(seat!=='all')anchor=Number(value)
}

function pause(){
  clearInterval(timer)
  timer=null
}

function togglePlay(){
  if(timer){ pause();return }
  timer=setInterval(()=>{
    if(++turn>=game().history.length)pause()
    show()
  },1600)
}

function inspector(){
  const t=trace()
  if(!t)return gameControls()+empty('此步未采样。请选择已存样本。')
  const s=t.sample,v=t.snapshots,b=t.batch,c=data.config.training
  const phases=['start','before','after','end'], titles=['轮初','批前','批后','轮末']
  const a=s.action_id
  const values=[['即时奖励',s.reward],['旧 V',s.old_value],['下一个旧 V',s.next_old_value],['TD 误差',s.td_error],['后续 GAE',s.next_gae],['原始 A',s.raw_advantage],['标准化 A',s.normalized_advantage],['目标 V',s.value_target]]
  const acts=s.legal_actions.map(k=>{
    const [x,y,z,w]=phases.map(p=>v[p]?.actions[k])
    return [action(k),fmt(x?.logit,6),fmt(w?.logit,6),fmt(x?.probability,7),fmt(y?.probability,7),fmt(z?.probability,7),fmt(w?.probability,7),delta(w?.delta)]
  })
  const history=game().history.slice(0,turn)
  return gameControls()+`<div class="line"><h2>${names[s.player_id]} · ${action(a)}</h2><button data-page="2">返回回放</button></div><small>策略 v${s.policy_version} · 第 ${s.step} 次决策 · 公开历史 [0, ${turn}) · ${s.terminated?'终局':'非终局'} · 旧 log π = ${fmt(s.old_log_prob,7)}</small>`+
    stats([['用于优化的 A',fmt(s.advantage,6)],['批前概率',pct(v.before?.actions[a]?.probability,4)],['批后概率',pct(v.after?.actions[a]?.probability,4)],['轮末概率',pct(v.end.actions[a].probability,4)]])+
    panel('01　决策时可见信息',`<div class="hand">${game().hands?hand(s.observation.slice(0,54)):'剩余 '+s.global_state[0]+' 张'}</div>
      <details><summary>公开历史 · ${turn} 手</summary>${history.map(h=>`<p>${names[h.player]} · ${action(h.action_id)}</p>`).join('')||'开局'}</details>`)+
    panel('02　回报与价值目标',table(['项目','数值'],values.map(([k,x])=>[k,fmt(x,7)]))+
      `<p>δ = ${fmt(s.reward)} + ${c.gamma} × ${fmt(s.next_old_value)} − ${fmt(s.old_value)} = ${fmt(s.td_error,6)}<br>
      A = δ + ${c.gamma} × ${c.gae_lambda} × ${fmt(s.next_gae,6)} = ${fmt(s.raw_advantage,6)}<br>
      V 目标 = 旧 V + 原始 A = ${fmt(s.value_target,6)}</p>
      <small>本轮 A 均值 ${fmt(s.advantage_mean,6)} · 标准化分母 ${fmt(s.advantage_scale,6)}</small>`)+
    panel('03　PPO 两个分支',table(['时点','log π','ratio','裁剪后','ratio × A','裁剪 × A','min 分支','平坦区','熵','价值误差²'],phases.map((p,i)=>{
      const r=v[p];return r?[titles[i],...[r.log_prob,r.ratio,r.bounded_ratio,r.raw,r.clipped].map(x=>fmt(x,7)),esc(r.branch),r.flat?'是':'否',fmt(r.entropy),fmt(r.critic_loss)]:[titles[i],'未保存']
    }))+`<p>ratio = exp(当前 log π − 旧 log π)，ε = ${c.clip_epsilon}。取较小乘积的负值，再减去 ${c.entropy_coef} × 熵。</p>`)+
    panel('04　批次实际更新',b?table(['第 '+b.index+' 批 · '+b.size+' 条','本条对均值的贡献','整批损失','整批梯度范数'],['actor','critic'].map(k=>[k,fmt(b['sample_'+k+'_loss'],8),fmt(b[k+'_loss'],7),fmt(b[k+'_grad_norm'],6)]))+empty('所有样本共同更新共享权重。即使单条策略项进入平坦区，其概率仍可变化。'):empty('早停前未更新本条样本'))+
    panel('05　合法候选 · '+acts.length+' 个，选中行高亮',table(['动作','初 logit','末 logit','轮初概率','批前','批后','轮末','差值'],acts,s.action_index))
}
let probeLevel='2'
function opening(other){
  const a=data.probe,b=other?.probe||a
  if(!a||(other&&!other.probe)||a.seed!==b.seed)return empty('缺少相同发牌的开局记录')
  const points=p=>({[p.level]:p,...p.other_levels})
  const left=points(a),right=points(b)
  const shared=Object.keys(left).filter(k=>right[k])
  if(!shared.length)return empty('没有可对比的级牌')
  if(!shared.includes(probeLevel))probeLevel=shared[0]
  const x=left[probeLevel].final,y=other?right[probeLevel].final:right[probeLevel].initial
  const keys=Object.keys(x).sort((i,j)=>Math.abs(x[j]-y[j])-Math.abs(x[i]-y[i]))
  const selector='<select id="probe-level" aria-label="固定开局级牌">'+options(shared.map(k=>[k,'打 '+ranks[k]]),probeLevel)+'</select>'
  const head='固定开局 · 种子 '+esc(a.seed)+'　'+selector
  const note=other?'':'同一副手牌，按概率变化幅度排序。'+(isDmc(data)?'DMC 概率含训练时的随机探索。':'')
  return panel(head,(note?empty(note):'')+table(['动作',other?'当前模型':'最终版',other?'对比模型':'起始版','概率差值'],keys.map(k=>[action(k),fmt(x[k],8),fmt(y[k],8),delta(x[k]-y[k])])))
}
function matchedResults(rows, label){
  if(!rows.length)return ''
  const points=v=>(v>0?'+':'')+fmt(100*v,2)
  const cells=rows.map(r=>{
    const c=r.comparison
    return [label(c.reference),label(r.a),c.reference_samples.toLocaleString(),c.samples.toLocaleString(),
      r.games,pct(c.reference_rate,2),pct(r.win_rate,2),points(c.difference),
      c.difference_ci95.map(points).join(' 至 '),fmt(c.reward_difference,3)]
  })
  return panel('同牌对照 · 对规则 AI',table(['对照版','实验版','对照决策数','实验决策数','各自局数','对照胜率','实验胜率','胜率差（百分点）','差值 95% 区间','平均得分差'],cells)+
    empty('实验版减去对照版。两队各自与规则 AI 在同一批牌上换边比赛。按整副牌配对重采样，区间只反映发牌波动。'))
}
function evaluation(){
  const ev=data.evaluation
  if(!ev)return empty()
  if(ev.final)return panel('逐状态动态规划',table(['余牌','最优','访问','初始 π','训练后 π','精确 Vπ','V*','Critic'],ev.final.map((r,i)=>[r.n,esc(r.best),ev.visits[i],ev.initial[i].policy.map(x=>pct(x)).join(' / '),r.policy.map(x=>pct(x)).join(' / '),fmt(r.exact),r.optimal,fmt(r.critic)])))
  const label=x=>esc(x.split('/').slice(-2).join('/'))
  const other=data.diagnostic.filter(r=>!r.comparison)
  const detail=matchedResults(data.diagnostic.filter(r=>r.comparison),label)+(other.length ? panel('追加评估 · 可压牌时的选择',table(['模型 A','模型 B','级牌','选择','局数','胜率','95% 区间','平均收益','可压次数','主动过牌率'],other.map(r=>[label(r.a),label(r.b),r.level==='all'?'2 到 A':ranks[r.level]||'—',r.policy==='sample'?'采样':'贪心',r.games,pct(r.win_rate,2),r.win_ci95?.map(x=>pct(x)).join(' – ')||'—',fmt(r.reward),r.can_beat[0],pct(r.optional_pass_rate[0],2)]))) : '')
  return detail+panel('固定发牌 · 交换双方',table(['模型 A','模型 B','局数','胜率','95% 区间','团队收益','胜 12 / 13 / 14','负 12 / 13 / 14'],ev.map(r=>[label(r.a),label(r.b),r.games,pct(r.win_rate),r.win_ci95?.map(x=>pct(x)).join(' – ')||'—',fmt(r.reward),...['win','loss'].map(k=>[2,3,4].map(i=>r.ranks[k+i]||0).join(' / '))])))+
    empty('固定发牌表使用贪心策略。按同一发牌的两次比赛成组重采样。小样本区间可能退化，不能据此推断真实胜率。')+levelResults(ev)+
    (data.probe?.other_levels&&Object.keys(data.probe.other_levels).length?opening():'')
}
function compare(other){
  if(!other)return empty('需要至少两个实验')
  const picker=`<div class="row"><b class="positive">${esc(id)}</b> 对比 <select id="compare">${options(runs.filter(r=>r!==id).map(r=>[r,r]),compareId)}</select></div>`
  if(other.config.duel)return picker+empty('这是对战记录。请在顶部打开该场比赛，或选择另一份训练实验。')
  const rows=[data,other]
  const mixed=isDmc(data)!==isDmc(other)
  return picker+`<p>按轮对齐曲线。比较前核对目标预算、实际决策和耗时。${rows.some(isDmc)?'DMC 的开局概率含训练时的随机探索。':''}</p>`+
    panel('训练预算',table(['实验','网络','价值估计','目标 / 轮','实际决策','总秒数'],rows.map((d,i)=>[esc(i?compareId:id),esc(d.config.actor.architecture),criticLabel(d),d.config.training.rollout_samples,d.metrics.at(-1)?.samples,fmt(d.metrics.reduce((a,x)=>a+x.performance.total_s,0),2)])))+
    `<div class="grid">${mixed?chart('决策 / 秒',...rows.map(d=>d.metrics.map(r=>r.performance.decisions_s))):chart('价值误差',...rows.map(d=>d.metrics.map(r=>r.dmc?.q_loss??r.ppo.critic_loss)))}${chart('采样收益',...rows.map(d=>d.metrics.map(r=>r.rollout.reward)))}</div>`+
    opening(other)+
    `<div class="grid">${rows.map(d=>panel('实验配置',`<pre>${esc(JSON.stringify(d.config,null,2))}</pre>`)).join('')}</div>`
}
async function show(p=page){
  const req=++request
  const visible=i=>duelTeams()?[0,2,4].includes(i):!(isDmc(data)&&i===3)
  if(!visible(p))p=0
  const labels=pages.slice()
  if(duelTeams())labels[0]='对战成绩'
  if(isDmc(data))labels[1]='DMC 指标'
  page=p
  document.querySelector('main').classList.toggle('is-replay',p===2)
  $('h1').textContent=labels[p]
  $('#path').textContent=id+'　/　'+(data.config?.game==='take'?'七张牌':'单副掼蛋')
  $('nav').innerHTML=labels.map((label,i)=>visible(i)?`<button class="${i===p?'active':''}" data-page="${i}"><i>${icons[i]}</i>${label}</button>`:'').join('')
  let other=null
  if(p===5&&compareId)other=await loadData(compareId)
  if(req!==request)return
  body.innerHTML=[overview,metrics,replay,inspector,evaluation,compare][p](other)
  const tape=$('.tape')
  if(tape)tape.scrollLeft=tape.scrollWidth
}
async function chooseGame(i){
  index=i;turn=0;samples=[]
  const g=game()
  if(g&&duelTeams())setSeat(g.team)
  if(g&&!duelTeams()&&!isDmc(data)){
    const records=await fetchJSON('/samples?id='+encodeURIComponent(id)+'&game='+g.game_id)
    if(g!==game())return
    samples=records
  }
  if(page===3)turn=samples[0]?.sample.history_end||0
  await show()
}
async function load(name){
  id=name
  $('#run').value=id
  data=await loadData(name)
  round=data.metrics.length-1
  compareId=runs.find(x=>x!==name)
  setSeat(data.replay[0]?.team??0)
  await chooseGame(0)
}
async function start(){
  runs=await fetchJSON('/runs')
  if(!runs.length){body.innerHTML=empty('还没有实验。先运行 python -m guandan.train --config configs/take_cards.yaml');return}
  const initial=id||new URLSearchParams(location.search).get('id')
  $('#run').innerHTML=options(runs.map(r=>[r,r]),initial)
  await load(runs.includes(initial)?initial:runs[0])
  const params=new URLSearchParams(location.search)
  if(params.get('view')==='evaluation'&&!params.has('turn'))await show(4)
  if(params.get('view')==='metrics'&&!params.has('turn'))await show(1)
  const gameIndex=data.replay.findIndex(g=>g.game_id===Number(params.get('game')))
  if(gameIndex>=0)await chooseGame(gameIndex)
  const focus=Number(params.get('turn'))
  if(params.has('turn')&&game()&&Number.isInteger(focus)&&focus>=0&&focus<game().history.length){
    const viewSeat=params.get('seat')?.toUpperCase()
    if(viewSeat && [...names].includes(viewSeat))setSeat(names.indexOf(viewSeat))
    turn=focus
    await show(params.get('view')==='sample'?3:2)
  }
}
document.addEventListener('click',async e=>{
  const b=e.target.closest('button')
  if(!b||b.disabled)return
  if(b.id==='play'){togglePlay();await show();return}
  pause()
  if(b.dataset.game!=null){
    page=2
    await chooseGame(+b.dataset.game)
    window.scrollTo(0,0)
    return
  }
  if(b.dataset.seat!=null)setSeat(b.dataset.seat)
  if(b.id==='own')turn=nextOwnTurn()
  if(b.id==='refresh'){
    const previous=game()?.game_id, position=turn, view=seat, base=anchor
    await start()
    const i=data?.replay.findIndex(g=>g.game_id===previous)
    if(i>=0){
      if(i!==index)await chooseGame(i)
      anchor=base
      setSeat(view)
      turn=Math.min(position,game().history.length)
      await show()
    }
    return
  }
  if(b.dataset.page!=null){
    if(+b.dataset.page===3&&!trace())turn=samples[0]?.sample.history_end||0
    await show(+b.dataset.page)
    window.scrollTo(0,0)
    return
  }
  if(b.id==='prev')turn--
  if(b.id==='next')turn++
  if(b.dataset.turn!=null)turn=+b.dataset.turn
  await show()
})
document.addEventListener('change',async e=>{
  pause()
  const k=e.target.id,v=e.target.value
  if(k==='run')return load(v)
  if(k==='game')return chooseGame(+v)
  if(k==='seat')setSeat(v)
  if(k==='compare')compareId=v
  if(k==='probe-level')probeLevel=v
  if(k==='round')round=+v
  if(k==='slider'||(k==='jump'&&v!==''))turn=+v
  await show()
})
document.addEventListener('keydown',e=>{
  if(page!==2||!data||!game()||e.altKey||e.metaKey||e.ctrlKey||e.target.matches('input,select'))return
  if(!['ArrowLeft','ArrowRight'].includes(e.key))return
  e.preventDefault()
  pause()
  turn=Math.max(0,Math.min(game().history.length,turn+(e.key==='ArrowRight'?1:-1)))
  show()
})
document.addEventListener('pointerdown',e=>{
  if(e.target.matches('#slider,#game,#seat,#jump')&&timer){
    pause()
    $('#play').textContent='▶ 播放'
  }
})
start().catch(e=>body.textContent=e.message)
