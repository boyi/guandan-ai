const $ = id => document.getElementById(id)
const example = `{
  "level": "2",
  "hand": "3S 3H 3D 4C 4D 5H 6H 7H 8H 9D 10C 10D JS JD QH QS KS KC KH AC AD 2S 2H BJ RJ",
  "history": ["上家:8S 8D", "我:9S 9H", "下家:过", "队友:过", "上家:10S 10H"]
}`
let revision = 0
let current = null
const suits = {S:'♠',H:'♥',D:'♦',C:'♣'}
const show = (id,visible) => { $(id).hidden = !visible }

function status(state, label) {
  $('status').dataset.state = state
  $('status').textContent = label
}
function reset() {
  revision++
  current?.abort()
  current = null
  $('recommend').disabled = false
  $('result-json').textContent = ''
  show('result-panel',false)
  for(const id of ['message','warnings','action']){
    show(id,false)
    $(id).replaceChildren()
  }
  $('engine').textContent = 'DMC · MAPPO　/　本地推理'
  show('idle',true)
  status('idle','等待输入')
}
function line(parent,tag,text) {
  const el = document.createElement(tag)
  el.textContent = text
  parent.append(el)
  return el
}
function card(parent,code) {
  const joker = code==='BJ'||code==='RJ'
  const suit = code.at(-1)
  const rank = joker?(code==='BJ'?'小':'大'):code.slice(0,-1)
  const el = line(parent,'span','')
  el.className='card'
  if(['D','H'].includes(suit)||code==='RJ')el.classList.add('red')
  el.setAttribute('aria-label',code)
  line(el,'span',rank)
  line(el,'span',joker?'王':suits[suit])
}
function render(r) {
  show('idle',false)
  const {ok,level,action,kind,positions,wild,error}=r
  // Keep the physical cards in the same left-to-right order as their positions.
  const cards=positions?.map(i=>r.hand[i-1])
  $('result-json').textContent=JSON.stringify({ok,level,action,kind,cards,positions,wild,error})
  show('result-panel',true)
  if(!r.ok){
    $('message').textContent=r.error
    show('message',true)
    status('error','停止 · 请核对')
    return
  }
  const out=$('action')
  const passing=r.action==='pass'
  line(out,'strong',passing?'过牌':'出牌 · '+r.kind)
  if(!passing){
    const group=line(out,'div','')
    group.className='cards'
    for(const code of cards)card(group,code)
    line(out,'p','从左起第 '+r.positions.join('、')+' 张')
    if(r.wild.length)line(out,'p','红心级牌配作 '+r.wild.join('、'))
  }else line(out,'p','不要选牌，点击游戏中的过牌按钮')
  const score=r.score_type==='q'?'预期得分 '+r.score.toFixed(3):'策略概率 '+(100*r.score).toFixed(1)+'%'
  $('engine').textContent='打 '+r.level+'　·　'+r.version+'　·　'+score+'　·　'+r.legal_count+' 个合法动作'
  $('warnings').textContent=r.warnings.join(' ')
  show('warnings',!!r.warnings.length)
  show('action',true)
  status('ready','已完成')
}
async function request() {
  reset()
  const id=revision
  const controller=new AbortController()
  current=controller
  const timeout=setTimeout(()=>controller.abort(),12000)
  try{
    let payload
    try { payload=JSON.parse($('state-json').value) }
    catch { throw new Error('请输入有效的局面 JSON，注意双引号、逗号和括号。') }
    status('loading','推理中')
    $('recommend').disabled=true
    const response=await fetch('/api/recommend',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload),signal:controller.signal})
    const result=await response.json()
    if(id===revision)render(result)
  }catch(error){
    if(id===revision)render({ok:false,action:'stop',error:error.name==='AbortError'?'本次超时，请重新确认局面。':error.message})
  }finally{
    clearTimeout(timeout)
    if(id===revision){
      $('recommend').disabled=false
      current=null
      if(window.innerWidth<=850)$('status').scrollIntoView({block:'center'})
    }
  }
}
async function copy(id,content) {
  const button=$(id)
  try{
    await navigator.clipboard.writeText(content)
    const old=button.textContent
    button.textContent='已复制'
    setTimeout(()=>{button.textContent=old},1300)
  }catch{
    if(id==='copy-result')window.getSelection().selectAllChildren($('result-json'))
    else location.href='/skydive.txt'
  }
}
$('state-json').placeholder=example
$('example').onclick=()=>{
  reset()
  $('state-json').value=example
  $('state-json').focus()
}
$('clear').onclick=()=>{
  reset()
  $('state-json').value=''
  $('state-json').focus()
}
$('recommend').onclick=request
$('copy-result').onclick=()=>copy('copy-result',$('result-json').textContent)
$('copy-guide').onclick=async()=>{
  const text=await (await fetch('/skydive.txt')).text()
  await copy('copy-guide',text.replace('http://127.0.0.1:8766',location.origin))
}
document.querySelector('.input').addEventListener('input',reset)
document.addEventListener('keydown',event=>{
  if((event.metaKey||event.ctrlKey)&&event.key==='Enter'&&!$('recommend').disabled){
    event.preventDefault()
    request()
  }
})
window.addEventListener('pageshow',reset)
fetch('/api/health').then(r=>r.json()).then(r=>{
  $('health').textContent=r.ok?'本机模型在线':'连接失败'
  $('health').classList.toggle('ready',r.ok)
}).catch(()=>{$('health').textContent='本机服务离线'})
