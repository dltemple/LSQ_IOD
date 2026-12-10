"""Write an offline replay of the one-observation experiment."""

import json
import random
from pathlib import Path


def write_demo(path: str | Path, records: list[dict], summary: dict) -> None:
    """Include the first four held-out orbit groups, with the worlds in blind order."""
    if not records:
        raise ValueError("a demo needs at least one orbit")
    ids = sorted({row["orbit_id"] for row in records})[:4]
    groups = []
    for orbit_id in ids:
        rows = [row for row in records if row["orbit_id"] == orbit_id]
        random.Random(f"world:{orbit_id}").shuffle(rows)
        groups.append(rows)
    payload = {
        "groups": groups,
        "episodes": summary["episodes"],
        "orbits": summary["independent_orbits"],
        "methods": summary["methods"],
    }
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    Path(path).write_text(_PAGE.replace("__REPLAY_DATA__", data), encoding="utf-8")


_PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">
<title>One more sighting | Orbit tracking lab</title>
<style>
:root{color-scheme:light;--ink:#162f3c;--dim:#526774;--line:#cbd4d4;--teal:#126457;--coast:#186d96;--fault:#b0531c;--burn:#814d92}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f3f4ef;font:16px/1.48 system-ui,sans-serif}main{max-width:66rem;margin:auto;padding:2.25rem 1.5rem 4rem}
h1,h2,p{margin:0}h1{font:clamp(2.4rem,6vw,4.5rem)/1.05 Georgia,serif;letter-spacing:-.045em;margin:.25rem 0 .7rem}h2{font:1.55rem/1.2 Georgia,serif;margin:.2rem 0 .7rem}
h3{margin:0 0 .35rem;font-size:1rem}.eyebrow,thead th,legend{font:700 .74rem/1.4 system-ui,sans-serif;letter-spacing:.08em;text-transform:uppercase}.eyebrow{color:var(--teal)}
.lead{max-width:46rem;color:#3b5360}.setup,.panel{background:#fffefa;border:1px solid var(--line);border-radius:12px}.setup{display:flex;flex-wrap:wrap;gap:1rem;margin:1.35rem 0 .85rem;padding:1rem 1.2rem;align-items:end}
label{display:grid;gap:.25rem;color:var(--dim);font-size:.83rem;font-weight:600}select,button{font:inherit;color:var(--ink);background:#fffefa;border:1px solid #9daead;border-radius:7px;padding:.48rem .78rem}
button:not(:disabled),select{cursor:pointer}button:hover:not(:disabled){border-color:var(--teal);background:#edf4f0}button:disabled{opacity:.5;cursor:default}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #cf8328;outline-offset:3px}
button.primary{background:var(--teal);color:white;border-color:var(--teal)}button.primary:hover:not(:disabled){background:#094b41;color:white}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:.85rem}.panel{padding:1.2rem 1.35rem;margin:0 0 .85rem;min-width:0}.muted,.note{color:var(--dim);font-size:.87rem}.spaced{margin-top:.7rem}
.flex,.controls{display:flex;align-items:center;flex-wrap:wrap;gap:.5rem}.push{margin-left:auto}.stamp{font:600 .85rem ui-monospace,monospace;color:var(--teal)}.readout,.metric{font:600 1.15rem/1.5 ui-monospace,monospace}
.readout{margin:.6rem 0}.controls{margin-top:1rem}.tags{display:flex;gap:.9rem;flex-wrap:wrap;font-size:.83rem}.dot{display:inline-block;width:.62rem;height:.62rem;border-radius:100%;margin-right:.22rem}
.chart{width:100%;height:125px;display:block;margin:.15rem 0 .5rem}.offers{display:grid;grid-template-columns:repeat(3,1fr);gap:.65rem;margin-top:.85rem}.offer{text-align:left;padding:.8rem}.offer strong,.offer small{display:block}.offer small{margin-top:.25rem;color:var(--dim)}.offer[aria-pressed=true]{border:2px solid var(--teal);background:#e8f4ef;color:#084c42;opacity:1}
.forecast{border-left:3px solid var(--teal);padding:.45rem .8rem;background:#edf5f1;margin-top:.8rem}.truth{padding:1rem;background:#263e4b;color:#fff;border-radius:7px;margin-top:.8rem}.truth small{color:#d1e0df}
details{margin-top:.4rem}summary{cursor:pointer;font-weight:650}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.86rem;margin:.85rem 0}th,td{text-align:right;white-space:nowrap;padding:.5rem;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}thead th{font-size:.63rem}button,select{min-height:2.55rem}footer{font-size:.82rem;color:var(--dim);margin-top:.65rem}
@media(max-width:680px){main{padding:1rem .8rem 2rem}.cols,.offers{grid-template-columns:1fr}.setup{gap:.6rem}.panel{padding:.95rem}.offer{display:flex;align-items:center;justify-content:space-between;gap:.4rem}.offer small{margin:0}}
</style>
<main>
<header><p class="eyebrow">Orbit tracking lab · blind replay</p><h1>One more sighting</h1>
<p class="lead">A telescope reports a satellite away from its predicted track. Is it coasting, did a sensor misread it, or did it maneuver? Read the history, then spend one observation to investigate.</p></header>
<div class="setup"><label>Held-out orbit<select id="orbit"></select></label><label>Possible world<select id="world"></select></label><label>Estimator<select id="method"></select></label><button class="push" id="reset">Restart replay</button></div>
<section class="cols">
<div class="panel"><div class="flex"><span class="eyebrow">01 / Sightings</span><span class="push stamp" id="counter"></span></div><h2>Observation log</h2>
<div aria-live="polite"><p id="obsTitle"></p><p class="readout" id="reading"></p><p class="note" id="noise"></p></div><div class="controls"><button id="back">Back</button><button class="primary" id="next">Next sighting</button><button id="skip">Go to decision</button></div></div>
<div class="panel"><p class="eyebrow">02 / Inference</p><h2>Which explanation fits?</h2>
<div id="belief" aria-live="polite"></div></div></section>
<section class="panel"><span class="eyebrow">03 / Telescope time</span><h2>Choose one follow-up</h2><p class="note" id="request"></p><div class="offers" id="offers"></div>
<div id="forecast" aria-live="polite"></div><div id="outcome"></div></section>
<section class="panel"><details><summary>Results across the full simulated test set</summary><div id="results"></div></details></section>
<footer id="scope"></footer></main>
<script type="application/json" id="data">__REPLAY_DATA__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent);
const id=s=>document.getElementById(s), opt=(s,text)=>new Option(text,s);
const names={robust:'Robust filter',bank:'Classical mode bank',gru:'GRU gate',transformer:'Transformer gate'};
const modes=['Coasting','Sensor fault','Maneuver'], colors=['#186d96','#b0531c','#814d92'];
const offers=['Same telescope','Second telescope','Radar range'], methods=Object.keys(D.methods);
let g=0,w=0,m=methods.includes('bank')?'bank':methods[0],step=0,chosen=null,revealed=false;
const viewed=new Set(), exposed=new Set(), key=()=>g+':'+w, row=()=>D.groups[g][w];
const n=(v,d=1)=>Number(v).toLocaleString('en-US',{maximumFractionDigits:d,minimumFractionDigits:d});
const dur=t=>(t>0?'+':'')+n(t,0)+' s', km=x=>n(x/1000,2)+' km', pct=x=>n(100*x,0)+'%';
const station=o=>(o.kind==='radar'?'Radar':'Telescope')+' '+(o.station+1);
const measured=(o,field)=>o.kind==='optical'
    ? o[field].map(a=>n(a*180/Math.PI*3600,1)+'″').join(' / ')
    : o[field].map(a=>n(a,1)+' m').join(' / ');
function put(node,text){id(node).textContent=text}
function init(){
 D.groups.forEach((a,i)=>id('orbit').add(opt(i,'Orbit '+(i+1))));
 methods.forEach(k=>id('method').add(opt(k,names[k])));id('method').value=m;
 id('orbit').onchange=e=>{g=+e.target.value;w=0;worlds();restart()};id('world').onchange=e=>{w=+e.target.value;restart()};
 id('method').onchange=e=>{m=e.target.value;render()};id('reset').onclick=restart;
 id('back').onclick=()=>{step=Math.max(0,step-1);render()};id('next').onclick=()=>{step=Math.min(step+1,row().times.length-1);render()};
 id('skip').onclick=()=>{step=row().times.length-1;render()};
 put('scope','Showing the first '+D.groups.length+' held-out orbit group'+(D.groups.length===1?'':'s')+' by ID. World labels are shuffled within each orbit. Within an orbit, the fault and maneuver worlds share every reading through the first post-event sighting. This replay scores position one nominal revolution later, not a guaranteed visible pass.');
 worlds();render();results();
}
function worlds(){id('world').replaceChildren(...D.groups[g].map((_,i)=>opt(i,'World '+String.fromCharCode(65+i))));}
function restart(){step=0;chosen=null;revealed=false;render()}
function plot(times,path){
 const W=370,H=115,L=39,R=10,T=8,B=22,lo=row().times[0],hi=Math.max(...row().offer_times);
 const x=t=>L+(t-lo)/(hi-lo)*(W-L-R), y=p=>T+(1-p)*(H-T-B);
 const grid=[0,.5,1].map(p=>'<line x1="'+L+'" x2="'+(W-R)+'" y1="'+y(p)+'" y2="'+y(p)+'" stroke="#d8e0df"/><text x="'+(L-5)+'" y="'+(y(p)+3)+'" text-anchor="end">'+pct(p)+'</text>').join('');
 const ticks=[lo,0,hi].filter((v,i,a)=>a.indexOf(v)===i).map(t=>'<text x="'+x(t)+'" y="'+(H-4)+'" text-anchor="middle">'+dur(t)+'</text>').join('');
 const lines=colors.map((color,j)=>{const pts=times.map((t,i)=>x(t)+','+y(path[i][j])).join(' ');
 return '<polyline points="'+pts+'" fill="none" stroke="'+color+'" stroke-width="2.1"/><circle cx="'+x(times.at(-1))+'" cy="'+y(path.at(-1)[j])+'" r="3.1" fill="'+color+'"/>'}).join('');
 return '<svg viewBox="0 0 '+W+' '+H+'" class="chart" role="img" aria-label="Mode probability by elapsed seconds, through the latest observed sighting" font-size="10" font-family="system-ui" fill="#53666d">'+grid+ticks+lines+'</svg>';
}
function render(){
 const r=row(),last=r.times.length-1,bought=chosen!==null,ready=step===last,obs=bought?r.offer_obs[chosen]:r.history_obs[step],time=bought?r.offer_times[chosen]:r.times[step];
 const b=r.before[m], a=bought?r.after[m][chosen]:null;
 put('counter',bought?'Follow-up received':(step+1)+' / '+(last+1));
 put('obsTitle',station(obs)+' · '+dur(time)+(bought?' · purchased sighting':step===r.surprise?' · first post-event sighting':''));
 put('reading',measured(obs,'residual'));
 put('noise',(obs.kind==='optical'?'Tangent-plane offsets from the nominal direction (arcseconds).':'Range offset from the nominal prediction (metres).')+' Sensor 1σ: '+measured(obs,'sigma')+'.');
 id('back').disabled=bought||step===0;id('next').disabled=bought||ready;id('skip').disabled=bought||ready;
 const path=r.path[m]?.slice(0,step+1);
 if(path){
   const times=r.times.slice(0,step+1);if(bought){path.push(a.weights);times.push(time)}
   id('belief').innerHTML=plot(times,path)+'<div class="tags">'+path.at(-1).map((p,j)=>'<span><b class="dot" style="background:'+colors[j]+'"></b>'+modes[j]+' <strong>'+pct(p)+'</strong></span>').join('')+'</div>';
 }else{id('belief').innerHTML='<p class="muted">The robust filter carries one orbit estimate. It downweights unusual readings and does not assign probabilities to causes.</p>'}
 put('request',!ready?'Finish the observation log to unlock the three offers.':bought?'Budget spent. Switch estimator to compare its answer on the same purchased reading.':'All offers cost one sighting. '+names[m]+' would request: '+offers[r.choices[m]]+'.');
 id('offers').replaceChildren(...offers.map((name,j)=>{const el=document.createElement('button');el.className='offer';el.disabled=!ready||bought;el.setAttribute('aria-pressed',String(chosen===j));
   const strong=document.createElement('strong'),small=document.createElement('small');strong.textContent=name;small.textContent=station(r.offer_obs[j])+' · '+dur(r.offer_times[j]);el.append(strong,small);
   el.onclick=()=>{if(ready&&!bought){chosen=j;viewed.add(key());render()}};return el}));
 id('forecast').innerHTML=!ready?'':('<div class="forecast"><small>One-revolution forecast · nominal 90% ellipsoid</small><p class="metric">'+km(b.radius90_m)+(a?' → '+km(a.radius90_m):'')+'</p><small>Volume-equivalent radius'+(bought?' before → after the purchased reading':' before buying a reading')+'. A long, narrow ellipsoid can contain errors larger than this radius.</small></div>');
 const out=id('outcome');out.replaceChildren();
 if(bought&&!revealed){const reveal=document.createElement('button');reveal.className='spaced';reveal.textContent='Reveal simulated truth';reveal.onclick=()=>{revealed=true;exposed.add(key());render()};out.append(reveal)}
 if(bought&&revealed){out.innerHTML='<div class="truth"><small>SIMULATED TRUTH</small><h3>'+modes[r.mode]+'</h3><p>One-revolution position error: <b>'+km(b.error_m)+' → '+km(a.error_m)+'</b>.</p><small>True position '+(a.inside90?'inside':'outside')+' the final 90% ellipsoid. A single case cannot establish calibration.</small></div>'}
 if(!bought&&viewed.has(key())){const note=document.createElement('p');note.className='note spaced';note.textContent=exposed.has(key())?'Replay: you have already seen the truth for this world.':'Replay: you have already seen a follow-up for this world.';out.append(note)}
}
function results(){
 const cv=D.methods.bank.policies.adaptive.coverage_by_mode;
 const caveat=cv ? '<p class="spaced"><strong>Uncertainty on maneuvers:</strong> the bank’s pooled calibration covered '+pct(cv.pooled.burn)+' of burn cases, versus '+pct(cv.pooled.nominal)+' of coasts. The nominal 90% level is not guaranteed for each cause.</p>' : '';
 const rows=methods.map(k=>{const q=D.methods[k],p=q.policies.adaptive,f=q.policies[q.validation_fixed];return '<tr><th scope="row">'+names[k]+'</th><td>'+km(p.position_rmse_m)+'</td><td>'+km(f.position_rmse_m)+'</td><td>'+pct(p.coverage90)+' / '+pct(p.calibrated_coverage90)+'</td><td>'+(p.false_burn_rate===undefined?'—':pct(p.false_burn_rate))+'</td></tr>'}).join('');
 id('results').innerHTML='<p class="note spaced">Each strategy buys one reading per case. The fixed strategy was selected on validation orbits. The adaptive strategy uses only the available observations to choose its look.</p>'+
 '<div class="scroll"><table><thead><tr><th scope="col">Estimator</th><th scope="col">Adaptive RMSE</th><th scope="col">Fixed RMSE</th><th scope="col">90% coverage: raw / calibrated</th><th scope="col">False alarms</th></tr></thead><tbody>'+rows+'</tbody></table></div>'+
 '<p class="note">'+D.episodes+' cases, '+D.orbits+' independent orbits. Coverage is the fraction of true positions inside a nominal 90% ellipsoid. The replay shows raw ellipsoids. The calibrated column rescales each method’s ellipsoids using separate simulated calibration orbits. False alarms are maneuver probabilities ≥ 50% for a coasting or fault case.</p>'+caveat;
}
init();
</script>
</html>
"""
