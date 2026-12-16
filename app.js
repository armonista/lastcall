'use strict';
const db=window.EXPERIMENT, $=s=>document.querySelector(s), root=$('#main');
const pct=x=>(x*100).toFixed(1)+'%', fix=x=>x.toFixed(2), two=i=>String(i).padStart(2,'0');
const conf=x=>x>.999?'>99.9%':pct(x);
const safe=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const letter=x=>'ABCD'.indexOf(x), answer=(r,x)=>r.choices[letter(x)]??'Invalid output';
const title=(x)=>x?'Check':'Trust';
const icons={
 check:'M5 12l4 4L19 6', back:'M20 12H4m7-7-7 7 7 7',next:'M4 12h16m-7-7 7 7-7 7',
 cross:'M6 6l12 12M6 18 18 6',verify:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6M7 10l2 2 4-4',
 replay:'M3 5v6h6M3 11a9 9 0 1 1 2 7', down:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
 arrow:'M5 18 18 5M7 5h11v11',book:'M12 6v15M2 4h6l4 2 4-2h6v15h-6l-4 2-4-2H2Z'
};
const icon=k=>'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+icons[k]+'"/></svg>';
const btn=(k,t,cl='',att='')=>'<button class="'+cl+'" data-do="'+k+'" '+att+'>'+t+'</button>';
const stat=(s,v,h='')=>'<div class="stat"><small>'+s+'</small><b>'+v+'</b><p>'+h+'</p></div>';
let tab='arena',g=Number(location.hash.slice(1))||1;
if(!Number.isInteger(g)||g<1||g>db.test.games)g=1;
let moves=[],revealed=false,budget=3,bell=0,position=1,left=3,risk=54,sample=null,busy=false,timer;
const cards=()=>db.cases.slice((g-1)*10,g*10);
const misses=r=>r.gold!==r.pick;
function infer(net,x){
 for(const [i,layer] of net.entries()){
   const a=layer.b.slice();
   layer.w.forEach((row,j)=>row.forEach((v,k)=>a[k]+=v*x[j]));
   x=i===net.length-1?a:a.map(v=>Math.max(0,v));
 }
 return x;
}
function decide(r,t,b){
 const q=infer(db.net,[2*r-1,t/10,b/5,Math.min(1,b/t),Math.max(0,t-b)/10]);
 const forced=b===0||b>=t;
 return {q,spend:forced?b>0:q[1]>q[0],forced,b};
}
function agent(rows,b=3){
 return rows.map((r,i)=>{const result=decide(r.risk,10-i,b);b-=Number(result.spend);return result});
}
function notify(t){
 clearTimeout(timer);$('#toast').textContent=t;
 timer=setTimeout(()=>$('#toast').textContent='',3200);
}
function modal(t,body){
 $('#dialog').innerHTML='<div class="row"><h2 id="title">'+t+'</h2>'+btn('close',icon('cross'),'circle','aria-label="Close"')+'</div>'+body;
 if(!$('#dialog').open)$('#dialog').showModal();
}
const amount=(v,s)=>v+' '+s+(v===1?'':'s');
function labels(r,pick){
 return r.choices.map((s,i)=>'<div class="choice '+(i===letter(pick)?'picked':'')+'"><small>'+'ABCD'[i]+'</small>'+safe(s)+'</div>').join('');
}
function start(game){
 g=game;moves=[];revealed=false;tab='arena';
 location.hash=String(game);render();window.scrollTo(0,0);
}
function badges(n){
 return [1,2,3].map((k)=>'<div class="ticket '+(k>n?'spent':'')+'"><span>'+two(k)+'</span>'+icon(k<=n?'verify':'check')+'<em></em></div>').join('');
}
function intro(k,t,p){
 return '<div class="intro"><div class="kicker">'+k+'</div><h1>'+t+'</h1><p>'+p+'</p></div>';
}
function arena(){
 const rows=cards(),bot=agent(rows),i=moves.length-Number(revealed),n=3-moves.filter(Boolean).length;
 if(i===10)return summary(rows,bot);
 const r=rows[i],wrong=misses(r),b=bot[i],taken=moves[i];
 const games='<select id="game" aria-label="Select round">'+Array.from({length:db.test.games},(_,j)=>'<option value="'+(j+1)+'" '+(g===1+j?'selected':'')+'>Round '+two(j+1)+'</option>').join('')+'</select>';
 const outcome=wrong?(taken?'Mistake caught':'Mistake missed'):(taken?'Already correct':'Good call');
 const feedback='<div class="feedback '+(wrong&&!taken?'bad':'')+'"><div class="row"><strong>'+outcome+'</strong><b>'+safe(answer(r,r.gold))+'</b></div><p>'+safe(r.proof)+'</p><div class="row"><span>You chose <b>'+title(taken)+'</b> · Agent chose <b>'+title(b.spend)+'</b></span>'+btn('trace','Why?','link','data-i="'+i+'"')+'</div></div>';
 const buttons='<div class="actions">'+btn('trust',icon('check')+' Trust answer <kbd>T</kbd>','trust')+btn('check',icon('verify')+' Use a check <kbd>C</kbd>','primary',n?'':'disabled')+'</div>';
 const count=who=>moves.reduce((s,a,j)=>s+Number(misses(rows[j])&&(who?bot[j].spend:a)),0);
 const dots=rows.map((q,j)=>'<div class="dot '+(j<moves.length?(misses(q)&&!moves[j]?'bad':'ok'):j===i?'now':'')+'">'+(j<moves.length?icon(misses(q)&&!moves[j]?'cross':'check'):j+1)+'</div>').join('');
 return `<div class="above"><div><div class="kicker">Human vs. Double DQN</div>
 <h1>Can you catch more mistakes?</h1>
 <p>Qwen answered 10 questions. You each get <b>3 checks</b>. Use them where you suspect a mistake.</p></div>
 <div class="picker">${games}</div></div>
 <div class="arena"><section class="card play">
 <div class="row round"><span>Question ${two(i+1)} <span class="dim">/ 10</span></span><span class="topic">${safe(r.topic)}</span><span class="mobileleft">${amount(n,"check")} left</span></div>
 <h2 class="question">${safe(r.question)}</h2>
 <div class="options">${labels(r,r.pick)}</div>
 <div class="prediction">
  <div><div class="eyebrow">Qwen2.5 · 3B picked</div><b>${safe(r.pick)} &nbsp; ${safe(answer(r,r.pick))}</b></div>
  <div class="confidence"><span>Token probability</span><strong>${conf(r.confidence)}</strong><div><i style="width:${pct(r.confidence)}"></i></div></div>
 </div>
 ${revealed?feedback+btn('next',(i===9?'See final score':'Next question')+' '+icon('next'),'primary wide'):buttons}
 </section>
 <aside><section class="card side"><div class="row"><h3>Checks left</h3><strong>${n} / 3</strong></div>
 <div class="tickets">${badges(n)}</div><p>A check fixes a wrong answer. You spend it even if the answer was correct.</p>
 <hr><h3>Mistakes caught</h3><div class="scores"><span>You <b>${count(false)}</b></span><span>Agent <b>${count(true)}</b></span></div>
 <div class="dots">${dots}</div></section>
 <div class="footnote">${icon('book')}<p>Each answer came from a local Qwen run. Python generated the questions and answer keys.</p></div></aside></div>`;
}
function summary(rows,bot){
 const errors=rows.filter(misses).length;
 const points=a=>a.reduce((t,check,i)=>t+Number(check&&misses(rows[i])),0);
 const you=points(moves),them=points(bot.map(b=>b.spend));
 const detail=rows.map((r,i)=>`<button data-do="trace" data-i="${i}" class="trace">
 <b>${two(i+1)}</b><span>${r.topic}</span><span class="${misses(r)?'red':'green'}">${misses(r)?'Wrong':'Right'}</span>
 <span>${title(moves[i])}</span><span>${title(bot[i].spend)}</span>${icon('arrow')}</button>`).join('');
 return intro('Round '+two(g)+' complete',you===them?'It’s a tie.':you>them?'You beat the agent.':'The agent wins this round.',
 'Qwen made '+errors+' mistakes. With 3 checks, the most anyone could catch was '+Math.min(errors,3)+'.')+
 `<div class="stats">${stat('You caught',you+' / '+errors,(10-errors+you)+' final answers correct')}${stat('Agent caught',them+' / '+errors,(10-errors+them)+' final answers correct')}${stat('Different decisions',moves.filter((m,i)=>m!==bot[i].spend).length+' / 10','Select a row to replay it')}</div>
 <div class="bar">${btn('again','Play next round '+icon('next'),'primary')}${btn('copy','Copy challenge','outline')}${btn('export','Download replay '+icon('down'),'outline')}</div>
 <section class="card pad"><h2>Decision replay</h2><div class="trace head"><span>#</span><span>Task</span><span>Qwen</span><span>You</span><span>Agent</span></div>${detail}</section>`;
}
function alternative(rows,i,b){
 if(b.spend===false && b.b===0)return '<div class="proof">The agent had no checks left. Replay an earlier decision to explore another path.</div>';
 let before=b.b,after=before,original=0,flipped=0,changed=[];
 for(let k=i;k<rows.length;k++){
   const r=rows[k],a=decide(r.risk,10-k,before).spend;
   const f=k===i?!a:decide(r.risk,10-k,after).spend;
   before-=Number(a);after-=Number(f);
   original+=Number(a&&misses(r));flipped+=Number(f&&misses(r));
   if(a!==f)changed.push(k+1);
 }
 return '<hr><h3>Replay from here</h3><p>Force the agent to '+title(!b.spend).toLowerCase()+' here, then let it decide on the same remaining answers. Changed choices at question '+changed.join(', ')+'.</p><div class="qrow"><div>Original catches <b>'+original+'</b></div><div>After the change <b>'+flipped+'</b></div></div>';
}
function trace(i){
 const rows=cards(),r=rows[i],b=agent(rows)[i];
 modal('Question '+two(i+1),`<p>${safe(r.question)}</p><p>Qwen picked <b>${safe(answer(r,r.pick))}</b>. The answer was <b>${safe(answer(r,r.gold))}</b>.</p>
 <div class="proof">${safe(r.proof)}</div><h3>Agent chose to ${title(b.spend).toLowerCase()}</h3>
 <p>Estimated chance of error <b>${pct(r.risk)}</b>. It had ${amount(b.b,"check")} for ${amount(10-i,"answer")}.</p>
 ${qPanel(b)}<p>Choosing the other action here would have ${misses(r)?(b.spend?'missed one mistake.':'caught one mistake.'):'made no difference to this answer.'} Later decisions depend on how many checks are left.</p>${moves.length===10?alternative(rows,i,b):''}`);
}
function qPanel(a){
 if(a.forced)return '<div class="proof">'+(a.b?'Enough checks for every remaining answer.':'No checks left. The agent must trust.')+'</div>';
 return '<div class="qrow"><div>Q · Trust <b>'+fix(a.q[0])+'</b></div><div>Q · Check <b>'+fix(a.q[1])+'</b></div></div><p>Q estimates how many mistakes the agent will catch from now to the end. It takes the larger estimate.</p>';
}
function results(){
 const s=db.test, scores=s.budgets[budget], entries=[
 ['dqn','Double DQN'],['dp','Dynamic programming'],['confidence','Low confidence'],['random','Random · expected'],['oracle','Perfect foresight']];
 const bars=entries.map(([k,t])=>`<div class="metric metric-${k}"><div class="row"><b>${t}</b><strong>${fix(scores[k])}</strong></div><div class="track"><i style="width:${pct(scores[k]/budget)}"></i></div></div>`).join('');
 const interval=scores.intervals.confidence;
 return intro('Held-out evaluation','Where should a check go?',
 s.n+' unseen questions, grouped into '+s.games+' fixed rounds of ten. Every strategy faced the same answers in the same order.')+
 `<div class="stats">${stat('Qwen accuracy',pct(s.accuracy),s.errors+' errors before review')}${stat('High-confidence errors',s.high_confident_errors,'Wrong with token probability above 95%')}${stat('Error detector AUROC',s.auc.toFixed(3),'Raw uncertainty scored '+s.raw_auc.toFixed(3))}</div>
 <div class="pair"><section class="card pad"><div class="row"><h2>Average catches</h2>
 <select id="budget" aria-label="Check budget">${[1,2,3,4,5].map(i=>'<option '+(i===budget?'selected':'')+' value="'+i+'">'+i+' check'+(i>1?'s':'')+'</option>').join('')}</select></div>
 <p>Mistakes corrected per 10 answers. Higher is better.</p>${bars}
 <p>Perfect foresight knows the key in advance. It sets an upper bound. Random shows the exact expected score.</p></section>
 <section class="card pad"><h2>How certain is the gap?</h2>
 <p>Double DQN minus low confidence, in catches per round.</p>
 <div class="estimate">${fix(scores.dqn-scores.confidence)} <small>95% interval &nbsp; [${fix(interval[0])}, ${fix(interval[1])}]</small></div>
 <p>${interval[0]<=0&&interval[1]>=0?'This interval includes zero. The experiment cannot clearly separate these strategies.':'This interval excludes zero on this sample.'} We resampled whole rounds 3,000 times.</p>
 <hr><h3>Does the error estimate help?</h3><p>Mean squared probability error (Brier score). Lower is better.</p>
 <div class="qrow"><div>Raw uncertainty <b>${s.raw_brier.toFixed(3)}</b></div><div>Risk model <b>${s.brier.toFixed(3)}</b></div></div>
 <p>One model, synthetic tasks, one-token answers. Performance on open-ended chat is unknown.</p></section></div>
 <section class="card pad below"><h2>Calibration by predicted risk</h2>
 <p>If the model assigns 40% risk to a group of answers, roughly 40% of them should be wrong.</p>
 <div class="cal"><b>Risk band</b><b>Count</b><b>Estimate</b><b>Observed</b>${s.reliability.map(v=>'<span>'+v.bin*20+'–'+(v.bin+1)*20+'%</span><span>'+v.count+'</span><span>'+pct(v.estimated)+'</span><span>'+pct(v.actual)+'</span>').join('')}</div>
 </section>`;
}
function field(k,s,v,min,max,label=''){
 return '<label class="slider" for="'+k+'"><span>'+s+'</span><b>'+v+label+'</b><input type="range" id="'+k+'" min="'+min+'" max="'+max+'" value="'+v+'"></label>';
}
function decisionUI(){
 const a=decide(risk/100,11-position,left);
 $('#decision').innerHTML='<div class="row"><h3>Agent decision</h3><strong class="verdict">'+title(a.spend)+'</strong></div>'+qPanel(a);
}
function chart(){
 const list=db.history.curve,top=Math.max(...list.map(v=>v.loss)),bottom=Math.min(...list.map(v=>v.loss));
 const pts=list.map((v,i)=>[(8+464*i/(list.length-1)).toFixed(1),(18+102*(top-v.loss)/(top-bottom||1)).toFixed(1)].join(',')).join(' ');
 return '<svg class="chart" viewBox="0 0 480 145" role="img" aria-label="Training loss across 25 windows"><path d="M8 18h464M8 70h464M8 120h464" stroke="#dee6eb"/><polyline points="'+pts+'" fill="none" stroke="#08785e" stroke-width="3.4" stroke-linejoin="round"/></svg>';
}
function learn(){
 const h=db.history, snap=h.snapshots[bell], action=Number(snap.online[1]>snap.online[0]), score=snap.target[action];
 return intro('Interactive notebook','Inside the agent',
 'A logistic model estimates the chance Qwen is wrong. A neural network learns when spending a check is worth it.')+
 `<div class="pair">
 <section class="card pad"><div class="kicker">01 &nbsp; Policy simulator</div><h2>Change the risk or the budget.</h2>
 ${field('risk','Estimated error risk',risk,0,100,'%')}${field('position','Question number',position,1,10)}${field('left','Checks remaining',left,0,5)}
 <div id="decision"></div></section>
 <section class="card pad"><div class="kicker">02 &nbsp; Experience replay</div><div class="row"><h2>Bellman target</h2><select id="bell" aria-label="Training update">${h.snapshots.map((v,i)=>'<option value="'+i+'" '+(i===bell?'selected':'')+'>Step '+v.update+'</option>').join('')}</select></div>
 <p>This training check caught a mistake. Its reward was 1. The next state had ${amount(Math.round(snap.next[1]*10),"answer")} and ${amount(Math.round(snap.next[2]*5),"check")} left.</p>
 <div class="cal"><b>Network</b><b>Trust</b><b>Check</b><b>Role</b><span>Online</span><span>${fix(snap.online[0])}</span><span>${fix(snap.online[1])}</span><span>Select</span><span>Target</span><span>${fix(snap.target[0])}</span><span>${fix(snap.target[1])}</span><span>Score</span></div>
 <p>The online network selects <b>${title(action)}</b>. The frozen network scores that choice. With γ = 1 the target is</p>
 <div class="math">1 + 1 × ${score.toFixed(3)} = ${snap.y.toFixed(3)}</div>
 <p>The current prediction was ${snap.prediction.toFixed(3)}. The update moves it toward ${snap.y.toFixed(3)} using Huber loss.</p></section>
 <section class="card pad"><div class="kicker">03 &nbsp; Training trace</div><h2>Neural network loss</h2>
 <p>${h.steps.toLocaleString()} replay transitions · ${h.updates.toLocaleString()} updates · 5 → 48 → 32 → 2</p>${chart()}
 <div class="row dim"><small>480 episodes</small><small>${h.curve.at(-1).episodes.toLocaleString()} episodes</small></div>
 <p>Mean Huber loss over each window of 480 simulated rounds. The training data contains ${db.training} distinct Qwen replies, sampled repeatedly.</p></section>
 <section class="card pad"><div class="kicker">04 &nbsp; Optional local inference</div><h2>Ask Qwen a fresh question</h2>
 <p>Run the FastAPI version on your machine with Ollama and qwen2.5:3b to collect an extra answer. It stays out of the benchmark.</p>
 <div id="fresh">${sample||'<div class="proof"><code>python -m uvicorn api:app</code></div>'}</div>
 ${btn('live',busy?'Waiting for Qwen…':'Run local model '+icon('arrow'),'outline',busy?'disabled':'')}</section>
 </div>`;
}
function render(){
 document.querySelectorAll('[data-nav]').forEach(n=>n.setAttribute('aria-current',n.dataset.nav===tab?'page':'false'));
 root.innerHTML=tab==='arena'?arena():tab==='results'?results():learn();
 if(tab==='learn')decisionUI();
}
function play(x){
 if(tab!=='arena'||revealed||moves.length>=10||(x&&moves.filter(Boolean).length===3))return;
 moves.push(x);revealed=true;render();
 if(innerWidth<750)root.querySelector('.wide').scrollIntoView({block:'nearest',behavior:'smooth'});
}
function advance(){
 if(!revealed)return;
 revealed=false;render();if(innerWidth<750||moves.length===10)window.scrollTo(0,0);
}
async function live(){
 if(busy)return;
 busy=true;render();
 try{
  if(!['localhost','127.0.0.1','::1'].includes(location.hostname))throw Error();
  const res=await fetch('/api/live',{method:'POST'});if(!res.ok)throw Error();
  const row=await res.json();
  sample='<p>'+safe(row.question)+'</p><div class="proof">Qwen picked <b>'+safe(answer(row,row.pick))+'</b> at '+conf(row.confidence)+'. Estimated error risk is '+pct(row.risk)+'.</div><p>'+safe(row.proof)+'</p>';
 }catch{sample='<p class="red">Open the local FastAPI app and start Ollama with qwen2.5:3b to run this experiment.</p>'}
 finally{busy=false;if(tab==='learn')render()}
}
document.addEventListener('input',e=>{
 const el=e.target, v=Number(el.value);
 if(el.type!=='range')return;
 if(el.id==='left')left=v;if(el.id==='risk')risk=v;if(el.id==='position')position=v;
 el.parentNode.querySelector('b').textContent=v+(el.id==='risk'?'%':'');decisionUI();
});
document.addEventListener('change',e=>{
 const n=Number(e.target.value);
 if(e.target.id==='game'){
  if(moves.length&&moves.length<10&&!confirm('Change round and clear this attempt?')){render();return}
  start(n);
 }
 if(e.target.id==='budget'){budget=n;render()}
 if(e.target.id==='bell'){bell=n;render()}
});
document.addEventListener('keydown',e=>{
 if(e.repeat||e.ctrlKey||e.metaKey||e.altKey||$('#dialog').open||tab!=='arena'||['SELECT','INPUT','BUTTON'].includes(e.target.tagName))return;
 if(e.key.toLowerCase()==='t')play(false);if(e.key.toLowerCase()==='c')play(true);if(e.key==='Enter')advance();
});
document.addEventListener('click',async e=>{
 const b=e.target.closest('button,a');if(!b)return;
 if(b.id==='brand'||b.dataset.nav){e.preventDefault();tab=b.dataset.nav||'arena';render();window.scrollTo(0,0);return}
 const k=b.dataset.do;
 if(k==='help')modal('How to play','<p>You and a trained agent independently review the same ten Qwen answers, in order.</p><h3>Trust</h3><p>Accept the answer and keep your checks. If the answer is wrong, you miss the mistake.</p><h3>Use a check</h3><p>Spend a check. You get 3 per round. The answer key corrects any mistake. Correct answers use up a check too.</p><h3>Win the round</h3><p>Catch more mistakes than the agent. The result appears after each choice. Select Why to inspect the agent. On a keyboard use T, C and Enter.</p><p>Token probability describes the first letter Qwen produced. A high value can still accompany a wrong answer.</p>');
 if(k==='close')$('#dialog').close();
 if(k==='check'||k==='trust')play(k==='check');
 if(k==='next')advance();
 if(k==='trace')trace(Number(b.dataset.i));
 if(k==='again')start(g%db.test.games+1);
 if(k==='live')await live();
 if(k==='copy'){
  const local=location.protocol==='file:'||['127.0.0.1','localhost'].includes(location.hostname);
  const text='I caught '+moves.filter((m,i)=>m&&misses(cards()[i])).length+' mistakes in Last Call, round '+two(g)+'. Can you beat my score?'+(local?'':(' '+location.href.split('#')[0]+'#'+g));
  try{await navigator.clipboard.writeText(text);notify('Challenge copied')}catch{modal('Share this round','<p>'+safe(text)+'</p>')}
 }
 if(k==='export'){
  const out={game:g,model:db.llm,answers:cards(),you:moves,agent:agent(cards())};
  const url=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download='last-call-'+g+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
 }
});
render();
