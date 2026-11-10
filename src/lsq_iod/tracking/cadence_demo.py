"""Write a self-contained replay of a pair of acquisition schedules on one orbit."""

import json
from pathlib import Path


def write_demo(path: str | Path, example: dict):
    """Draw only the two observed schedules, with probabilities in chronological order."""
    rows = {}
    for name, key in (("ordinary", "ordinary"), ("early-other", "early_other")):
        row = example[key]
        rows[name] = {k: row[k] for k in ("times", "burn_p", "paid_s", "paid_station", "error_m")}
    data = {k: example[k] for k in ("orbit", "onset_s", "mode", "historical_threshold", "thresholds")}
    data["rows"] = rows
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    Path(path).write_text(_PAGE.replace("__EXAMPLE__", payload))


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One earlier sighting · Orbit Tracking Lab</title>
<style>
:root{--paper:#faf9f5;--ink:#132d38;--dim:#485f68;--line:#d0dad6;--green:#007568;--blue:#42649a;--amber:#805128}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.48 system-ui,-apple-system,sans-serif}
main{max-width:1130px;margin:auto;padding:28px 5% 34px}header{display:flex;align-items:center;justify-content:space-between;gap:12px;border-bottom:1px solid var(--line);padding-bottom:13px;color:var(--dim);font-size:12px;letter-spacing:.065em}header b,.kicker{color:var(--green);font-weight:750}.kicker{display:block;letter-spacing:.055em;font-size:11px;text-transform:uppercase}
h1{font:clamp(38px,5.1vw,65px)/1.1 Georgia,serif;letter-spacing:-.04em;margin:26px 0 8px}.lede{max-width:840px;margin:0;color:var(--dim);font-size:clamp(16px,1.8vw,20px)}
.toolbar{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:12px 28px;padding:20px 0 16px;border-block:1px solid var(--line);margin-top:23px}
fieldset{padding:0;margin:0;border:0}legend,.clock-title{font-size:13px;font-weight:700;margin-bottom:5px}.choices{display:flex;flex-wrap:wrap;gap:7px 15px}label{cursor:pointer}input[type=radio]{margin:0 4px 0 0;accent-color:var(--green)}input:focus-visible{outline:2px solid var(--green);outline-offset:2px}input[type=range]{max-width:100%;width:240px;accent-color:var(--green)}
.clock-title{display:block}.clock-title output{color:var(--green);padding-left:9px;font-variant-numeric:tabular-nums;font-size:14px}.clock{min-width:160px;display:grid}
.figure{margin:19px 0 0}.figure h2{margin:0 0 2px;font-size:21px;letter-spacing:-.025em}.keys{display:flex;flex-wrap:wrap;gap:5px 19px;color:var(--dim);font-size:13px;margin:8px 0 0}.keys span{white-space:nowrap}.mark{color:var(--ink);font-size:17px;vertical-align:-1px}
.chart{display:block;width:100%;height:auto;overflow:visible}.chart text{font:12px system-ui,sans-serif;fill:var(--dim);font-variant-numeric:tabular-nums}.chart .name{font-size:14px;font-weight:700}.chart .tiny{font-size:11px}
.summary{display:grid;grid-template-columns:1fr 1fr;gap:17px 28px;margin-top:8px}.summary article{border-top:2px solid var(--blue);padding:9px 0 2px}.summary article+article{border-color:var(--green)}.summary h3{margin:3px 0 0;font-size:19px;line-height:1.25;letter-spacing:-.025em}.summary p,.caption{margin:4px 0 0;color:var(--dim);font-size:14px}
.explain{margin:15px 0 0;padding:12px 0;border-block:1px solid var(--line);font-size:15px}footer{margin-top:12px;color:var(--dim);font-size:12px}.sr{position:absolute;width:1px;height:1px;clip-path:inset(50%);overflow:hidden}
@media(max-width:670px){main{padding:15px 5% 24px}.toolbar{align-items:flex-start;margin-top:17px}.clock{width:100%}input[type=range]{width:100%}header{font-size:10px}.summary{grid-template-columns:1fr;gap:10px}.keys{gap:3px 13px}.figure{margin-top:14px}.figure h2{font-size:19px}}
</style></head><body><main>
<header><b>ORBIT TRACKING LAB</b><span>OBSERVATION CADENCE &nbsp;/&nbsp; PAIRED REPLAY</span></header>
<h1>One earlier sighting</h1><p class="lede">The same spacecraft, the same routine readings, and one purchase. Compare using a second telescope at 90 seconds with keeping the usual late appointment.</p>
<section class="toolbar" aria-label="Replay controls"><fieldset><legend>Burn alarm threshold</legend><div class="choices">
<label><input id="cal" type="radio" name="cut" value="cal" checked>Calibrated per schedule</label>
<label><input id="common" type="radio" name="cut" value="common">Same historical threshold</label></div></fieldset>
<label class="clock"><span class="clock-title">Show readings through <output id="stamp" for="scrub">204 s</output></span>
<input type="range" id="scrub" min="0" max="204" value="204" step="1" aria-label="Seconds from pass start"></label></section>
<figure class="figure"><h2>When would each schedule call a burn?</h2><div class="keys">
<span><b class="mark">•</b> Routine sighting</span><span><b class="mark">◆</b> Purchased sighting</span><span><b class="mark">○</b> First alarm</span><span><b class="mark">┄</b> Alarm threshold</span></div>
<div id="graph"></div><figcaption class="caption">Burn probability steps only when a reading arrives. The vertical marker shows the simulated event time; neither tracker receives it.</figcaption></figure>
<section class="summary" aria-label="Alarm details"><article><span class="kicker">Usual late appointment</span><h3 id="a0"></h3><p id="d0"></p></article>
<article><span class="kicker">Other telescope at 90 s</span><h3 id="a1"></h3><p id="d1"></p></article></section>
<p class="explain" id="explain"></p><footer id="foot"></footer></main>
<script type="application/json" id="payload">__EXAMPLE__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('payload').textContent),id=x=>document.getElementById(x);
const ks=['ordinary','early-other'],names=['Usual late appointment','Other telescope at 90 s'],colors=['#42649a','#007568'];
const toF=(v,d=1)=>Number(v).toFixed(d),station=x=>x===2?'radar':'telescope '+(x+1);
const labelMode=['a clean orbit','an optical outlier','a spacecraft burn','a drifting telescope'];
function render(){
 const current=Number(id('scrub').value),common=id('common').checked,compact=window.innerWidth<670,W=compact?410:960,H=compact?360:318;
 const L=compact?39:53,R=compact?15:22,base=H-43,rowH=compact?77:65,bases=[base-rowH-53,base];
 const X=t=>L+(W-L-R)*t/204,Y=(j,p)=>bases[j]-p*rowH;let svg='';
 const text=(x,y,s,opt='')=>'<text x="'+x+'" y="'+y+'" '+opt+'>'+s+'</text>';
 const line=(x1,y1,x2,y2,attr)=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" '+attr+'/>';
 const diamond=(x,y,c)=>'<path d="M '+x+' '+(y-5)+' l 5 5 -5 5 -5 -5 z" fill="'+c+'" stroke="#faf9f5" stroke-width="1.2"/>';
 id('stamp').value=current+' s';
 const visibleOnset=D.mode!==0&&D.onset_s<=current;
 if(visibleOnset){const x=X(D.onset_s);svg+=line(x,30,x,base,'stroke="#805128" stroke-width="1.5" stroke-dasharray="4 4"')+
 text(x,17,(D.mode===2?'Burn onset':'Event onset')+' · '+toF(D.onset_s)+' s','text-anchor="middle" style="fill:#805128;font-weight:650"');}
 for(const [j,key] of ks.entries()){
  const row=D.rows[key],col=colors[j],t=row.times,p=row.burn_p,raw=D.thresholds[key],cut=common?D.historical_threshold:(typeof raw==='number'?raw:raw.threshold);
  svg+=text(L,bases[j]-rowH-12,names[j],'class="name" style="fill:'+col+'"');
  for(const y of [0,1]){svg+=line(L,Y(j,y),W-R,Y(j,y),'stroke="#d0dad6"')+text(L-6,Y(j,y)+4,(y*100)+'%','text-anchor="end" class="tiny"');}
  svg+=line(L,Y(j,cut),W-R,Y(j,cut),'stroke="'+col+'" stroke-dasharray="5 5" opacity=".65"');
  const shown=t.map((v,i)=>({t:v,p:p[i]})).filter(v=>v.t<=current);
  if(shown.length){let pts='M '+X(shown[0].t)+' '+Y(j,shown[0].p);
   for(const v of shown.slice(1))pts+=' H '+X(v.t)+' V '+Y(j,v.p);
   pts+=' H '+X(current);svg+='<path d="'+pts+'" fill="none" stroke="'+col+'" stroke-width="2.1"/>';
   for(const v of shown){const x=X(v.t),y=Y(j,v.p);
    svg+=v.t===row.paid_s?diamond(x,y,col):'<circle cx="'+x+'" cy="'+y+'" r="2.7" fill="'+col+'"/>';}}
  const i=shown.findIndex(v=>v.p>=cut),alarm=i<0?null:shown[i].t;
  if(i>=0)svg+='<circle cx="'+X(alarm)+'" cy="'+Y(j,shown[i].p)+'" r="7.1" fill="none" stroke="'+col+'" stroke-width="2.4"/>';
  const wait=D.mode===2&&alarm!==null?alarm-D.onset_s:null;
  id('a'+j).textContent=alarm===null?(current<204?'No alarm yet':'No alarm'):D.mode!==2?'False alarm at '+toF(alarm)+' s':wait<=0?'Premature alarm at '+toF(alarm)+' s':toF(wait)+' s after the burn';
  id('d'+j).textContent=(alarm!==null&&D.mode===2&&wait>0?'First alarm at '+toF(alarm)+' s. ':'')+
   'Threshold '+toF(cut*100,2)+'%. '+(row.paid_s<=current?'Bought ':'Scheduled: ')+station(row.paid_station)+' at '+toF(row.paid_s)+' s.';
 }
 for(const t of (compact?[0,45,90,135,180,204]:[0,30,60,90,120,150,180,204]))svg+=line(X(t),base,X(t),base+5,'stroke="#83979b"')+text(X(t),base+20,t,'text-anchor="middle" class="tiny"');
 svg+=text((L+W-R)/2,H-3,'Elapsed time from pass start (seconds)','text-anchor="middle"');
 id('graph').innerHTML='<svg class="chart" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Burn probability in percent for both schedules, from zero to 204 seconds"><title>Paired alarm timeline</title>'+svg+'</svg>';
 id('explain').textContent=common?'Both schedules now use the same alarm rule. Any difference can only follow a difference in the acquired measurements.':'Each schedule uses its own threshold fitted to the same false-alarm budget. Its alarm can move even before its first different reading. Switch thresholds to separate those effects.';
 id('foot').textContent='One illustrative development orbit, simulated as '+labelMode[D.mode]+'. Both schedules receive '+(D.rows.ordinary.times.length-1)+' identical routine readings and one paid reading. Population results are in the study.';
}
id('scrub').oninput=render;for(const c of document.querySelectorAll('input[name=cut]'))c.onchange=render;window.addEventListener('resize',render);render();
</script></body></html>
"""
