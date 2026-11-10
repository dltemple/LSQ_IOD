"""Write an offline replay of the blind filter, one acquired sighting at a time."""

import json
import random
from pathlib import Path


def write_demo(path: str | Path, passes: list[dict]) -> None:
    """Write self-contained HTML. Pass order does not disclose the four causes."""
    if not passes or any(not p["frames"] for p in passes):
        raise ValueError("provide at least one pass with acquired sightings")
    shuffled = list(passes)
    random.Random(1579).shuffle(shuffled)
    packed = json.dumps(shuffled, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    Path(path).write_text(_HTML.replace("__PASSES__", packed), encoding="utf-8")


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Burn or telescope? · Orbit Tracking Lab</title>
<style>
:root{color-scheme:light;--paper:#faf9f5;--ink:#132d38;--dim:#475e66;--rule:#c9d4cf;--teal:#00685d;--soft:#eaf1ed;--violet:#755488;--blue:#395f92;--orange:#9d4d26}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.45 system-ui,-apple-system,sans-serif}
main{max-width:1160px;margin:0 auto;padding:22px clamp(17px,4vw,55px) 30px}
header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--rule);padding-bottom:13px;font-size:12px;letter-spacing:.105em;font-weight:700;color:var(--dim)}header b{color:var(--teal)}
h1,h2,h3,p{margin:0}h1{font:500 clamp(38px,6vw,66px)/1.06 Georgia,serif;letter-spacing:-.045em;margin:24px 0 8px}
.lede{color:var(--dim);font-size:clamp(15px,2vw,19px);max-width:79ch}.label{display:block;text-transform:uppercase;letter-spacing:.1em;font-size:11px;font-weight:750;color:var(--teal)}
nav{display:flex;gap:14px;align-items:flex-end;flex-wrap:wrap;border-block:1px solid var(--rule);padding:14px 0;margin:20px 0 0}
select,button{font:inherit;border-radius:4px;border:1px solid #a7b8b1;background:var(--paper);color:var(--ink);padding:7px 12px;cursor:pointer}
select{margin-top:4px}button:disabled{opacity:.44;cursor:default}button.primary{background:var(--teal);border-color:var(--teal);color:#fff}
:focus-visible{outline:3px solid #b46e0b;outline-offset:3px}.transport{display:flex;gap:8px;align-items:center}
#position{font-variant-numeric:tabular-nums;color:var(--dim);font-size:14px}.slider{flex:1;min-width:100px;margin-left:auto}.slider input{width:100%;accent-color:var(--teal);cursor:pointer}
.grid{display:grid;grid-template-columns:1.08fr 1fr;column-gap:32px}article{padding-top:21px;min-width:0}article+article{border-left:1px solid var(--rule);padding-left:28px}
h2{margin:4px 0 1px;font-size:clamp(19px,2.7vw,25px);letter-spacing:-.03em;line-height:1.2}.note,.axis{font-size:13px;color:var(--dim)}
.chart{display:block;width:100%;height:auto;margin:12px 0 0;overflow:visible}.chart text{font-family:system-ui,sans-serif;fill:var(--dim)}
.tags{display:flex;gap:6px 16px;flex-wrap:wrap;font-size:13px;padding-top:5px}
.tag{display:inline-flex;gap:5px;align-items:center;white-space:nowrap}.tag b{font-variant-numeric:tabular-nums}.key{font-weight:850;font-size:15px}
.guess{border-block:1px solid var(--rule);padding:16px 0;margin-top:19px}.guess form{display:flex;gap:9px 20px;align-items:flex-end;flex-wrap:wrap}
fieldset{border:0;padding:0;margin:0;min-width:0}legend{font-weight:700;margin-bottom:6px}.options{display:flex;gap:4px 13px;flex-wrap:wrap}.options label{white-space:nowrap}.options input{accent-color:var(--teal);margin:0 2px 0 0}
.output{margin-top:15px;background:var(--soft);border-left:3px solid var(--teal);padding:12px 16px}.output h3{font-size:20px;margin:3px 0}.output .chart{max-width:630px}.output p{color:var(--dim)}
footer{margin-top:14px;font-size:12px;color:var(--dim)}.sr{position:absolute;left:-9999px;width:1px;height:1px;overflow:hidden}
@media(max-width:720px){.grid{display:block}article+article{border-left:0;border-top:1px solid var(--rule);padding-left:0;margin-top:14px}.slider{flex-basis:100%}main{padding-top:14px}.guess button{margin-top:6px}header{font-size:10px}}
</style></head><body><main>
<header><b>ORBIT TRACKING LAB</b><span>BLIND TRACKING &nbsp;/&nbsp; INTERACTIVE REPLAY</span></header>
<h1>Burn or telescope?</h1>
<p class="lede">An off-course reading could mean the spacecraft moved or one telescope drifted. Inspect the next sighting, watch the filter update, then name the cause.</p>
<nav aria-label="Replay controls">
<label><span class="label">Simulated pass</span><select id="pass"></select></label>
<div class="transport"><button id="prev" type="button">Previous</button><button id="next" type="button" class="primary">Next sighting</button></div>
<span id="position" aria-live="polite"></span><label class="slider"><span class="label">Observation log</span><input id="scrub" type="range" min="0" step="1" aria-label="Current sighting"></label>
</nav>
<section class="grid" aria-label="Observed evidence">
<article><span class="label">01 &nbsp; / &nbsp; Measurements</span><h2 id="sensor"></h2><p id="reading" class="note"></p>
<div id="innov"></div><div class="tags" id="channels"></div><p class="axis">Difference from the filter’s prediction, in predicted standard deviations. Each point is one channel of one observation.</p></article>
<article><span class="label">02 &nbsp; / &nbsp; Inference</span><h2>What has happened so far?</h2><p class="note">Probability after the current sighting, by cause.</p><div id="odds"></div><div class="tags" id="belief"></div><p class="axis">“No event yet” includes the possibility of a later event.</p></article>
</section>
<section class="guess"><form id="ballot"><fieldset id="picks"><legend>What’s your call?</legend><div class="options" id="options"></div></fieldset>
<button type="submit" id="reveal" disabled>Reveal cause</button></form><div hidden class="output" id="answer" role="region" aria-labelledby="verdict">
<span class="label">Simulation truth</span><h3 id="verdict"></h3><p id="explanation"></p><div id="error"></div>
<p class="axis">Each point compares that sighting’s forecast with the true position one orbit after the common pass cutoff.</p></div><span id="announcement" class="sr" aria-live="polite"></span></section>
<footer>Four matched worlds from one development orbit. Every pass uses the same station schedule, noise and single extra sighting. These examples illustrate the filter; use the study to compare accuracy.</footer>
</main><script type="application/json" id="data">__PASSES__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent),id=x=>document.getElementById(x);
const names=['No event yet','One bad reading','Spacecraft burn','Telescope drift'],truth=['Clean pass','One bad reading','Spacecraft burn','Telescope drift'];
const colors=['#00685d','#755488','#a74723','#395f92'],patterns=['','3 3','8 3','11 3 2 3'],channelColors=['#00685d','#755488','#395f92'],glyph=['●','◆','■'];
let active=0,step=0,guess=null,revealed=false;
const fmt=(v,d=1)=>Number(v).toFixed(d), pct=v=>Math.round(v*100)+'%', disp=()=>D[active], frames=()=>disp().frames.slice(0,step+1);
function key(name,color,label){return '<span class="tag"><span class="key" style="color:'+color+'" aria-hidden="true">'+label+'</span>'+name+'</span>'}
function plot(rows,kind){
 const W=485,H=166,L=44,R=13,T=20,B=32,bottom=H-B,yh=bottom-T,maxT=Math.max(30,Math.ceil(rows.at(-1).time_s/30)*30);
 const xs=t=>L+(W-L-R)*t/maxT, ticks=[0,maxT/4,maxT/2,3*maxT/4,maxT]; let classes,scale,yt,axis;
 if(kind==='odds'){classes=names.map((_,i)=>rows.map(f=>[f.time_s,f.probabilities[i]]));scale=[0,1];yt=[0,.5,1];axis='Probability';}
 else if(kind==='error'){classes=[rows.map(f=>[f.time_s,f.forecast_error_m/1000])];let top=Math.max(1,...classes[0].map(x=>x[1]));top=top>10?Math.ceil(top/10)*10:Math.ceil(top);scale=[0,top];yt=[0,top/2,top];axis='Position error (km)';}
 else{classes=[0,1,2].map(c=>rows.flatMap(f=>{const i=f.channels.indexOf(c);return i<0?[]:[[f.time_s,f.innovation_sd[i]]]}));const limit=Math.max(2,Math.ceil(Math.max(...classes.flat().map(x=>Math.abs(x[1])))/2)*2);scale=[-limit,limit];yt=[-limit,0,limit];axis='Innovation (σ)';}
 const ys=v=>bottom-(v-scale[0])*yh/(scale[1]-scale[0]),pos=(v,y)=>fmt(v,2)+','+fmt(y,2);
 let body='<text x="'+L+'" y="12" font-size="11">'+axis+'</text>';
 for(const y of yt){const py=ys(y),val=kind==='odds'?pct(y):Number(y.toFixed(1));body+='<line x1="'+L+'" x2="'+(W-R)+'" y1="'+py+'" y2="'+py+'" stroke="#d2dbd6"/><text x="'+(L-7)+'" y="'+(py+4)+'" text-anchor="end" font-size="11">'+val+'</text>';}
 for(const t of ticks){body+='<text x="'+xs(t)+'" y="'+(bottom+15)+'" text-anchor="middle" font-size="10.5">'+Math.round(t)+'</text>';}
 body+='<text x="'+(W-9)+'" y="'+(H-1)+'" text-anchor="end" font-size="10.5">Seconds since pass start</text>';
 classes.forEach((pts,j)=>{if(!pts.length)return;const color=kind==='innov'?channelColors[j]:kind==='odds'?colors[j]:'#00685d';
 if(kind!=='innov'){body+='<polyline points="'+pts.map(p=>pos(xs(p[0]),ys(p[1]))).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2.4" stroke-dasharray="'+(kind==='odds'?patterns[j]:'')+'"/>';}
 const dots=kind==='innov'?pts:[pts.at(-1)];for(const [t,v] of dots){const x=xs(t),y=ys(v);
 if(kind==='innov'&&j===1)body+='<path d="M'+x+' '+(y-3.4)+'l3.4 3.4 -3.4 3.4 -3.4 -3.4z" fill="'+color+'"/>';
 else if(kind==='innov'&&j===2)body+='<rect x="'+(x-2.9)+'" y="'+(y-2.9)+'" width="5.8" height="5.8" fill="'+color+'"/>';
 else body+='<circle cx="'+x+'" cy="'+y+'" r="3" fill="'+color+'"/>';
 }});
 return '<svg class="chart" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+axis+' by elapsed seconds through sighting '+(step+1)+'">'+body+'</svg>';
}
function render(){
 const p=disp(),rows=frames(),f=rows.at(-1),n=p.frames.length;
 id('position').textContent='Sighting '+(step+1)+' of '+n;id('scrub').max=n-1;id('scrub').value=step;id('scrub').setAttribute('aria-valuetext',id('position').textContent);
 id('prev').disabled=step===0;id('next').disabled=step===n-1;
 id('sensor').textContent=(f.kind==='optical'?'Telescope '+(f.station+1):'Range radar')+' · '+fmt(f.time_s,0)+' s';
 const labels=['Angle 1','Angle 2','Range'],vals=f.channels.map((c,i)=>labels[c]+': '+fmt(c===2?f.residual[i]:f.residual[i]*180/Math.PI*3600,1)+(c===2?' m':'″')).join('   ·   ');
 id('reading').textContent=vals+' relative to the nominal orbit.';
 id('innov').innerHTML=plot(rows,'innov');id('channels').innerHTML=labels.map((m,i)=>key(m,channelColors[i],glyph[i])).join('');
 id('odds').innerHTML=plot(rows,'odds');id('belief').innerHTML=names.map((m,i)=>key(m+' <b>'+pct(f.probabilities[i])+'</b>',colors[i],['━','┄','╌','┅'][i])).join('');
 id('picks').disabled=revealed;id('reveal').disabled=guess===null||revealed;id('answer').hidden=!revealed;
 if(revealed){const m=p.mode;id('verdict').textContent=(guess===m?'Correct: ':'Actual cause: ')+truth[m]+'.';
  const onset=m===0?'No event occurred.':(m===1?'Fault assigned at ':'Event began at ')+fmt(p.onset_s,1)+' s.';
  id('explanation').textContent=onset+' One-orbit error from this sighting: '+fmt(f.forecast_error_m/1000,2)+' km.';id('error').innerHTML=plot(rows,'error');}
 else{id('verdict').textContent='';id('explanation').textContent='';id('error').replaceChildren();}
}
D.forEach((_,i)=>id('pass').add(new Option('Pass '+String.fromCharCode(65+i),i)));
truth.forEach((n,i)=>{const el=document.createElement('label'),input=document.createElement('input');input.type='radio';input.name='cause';input.value=i;input.onchange=()=>{guess=i;render()};el.append(input,n);id('options').append(el)});
id('pass').onchange=e=>{active=Number(e.target.value);step=0;guess=null;revealed=false;id('ballot').reset();id('announcement').textContent='';render()};
id('prev').onclick=()=>{step=Math.max(0,step-1);render()}; id('next').onclick=()=>{step=Math.min(disp().frames.length-1,step+1);render()};
id('scrub').oninput=e=>{step=Number(e.target.value);render()};id('ballot').onsubmit=e=>{e.preventDefault();if(guess===null||revealed)return;revealed=true;render();id('announcement').textContent=id('verdict').textContent+' '+id('explanation').textContent;};
render();
</script></body></html>
"""
