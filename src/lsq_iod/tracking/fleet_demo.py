"""A self-contained replay of four optical tracks and one shared radar slot."""

import json
from math import sinh
from pathlib import Path

from .cadence import HISTORICAL_ALARM
from .cadence_sim import EARLY_TIME_S


def write_demo(path: str | Path, example: dict) -> None:
    public, truth = [], []
    for track, features in zip(example["tracks"], example["features"], strict=True):
        without, with_range = track["paths"]
        prefix = [i for i, t in enumerate(without["times"]) if t < EARLY_TIME_S]
        if len(features) != len(prefix) + 1:
            raise ValueError("expected an optical token per acquired sighting and one offer token")
        public.append(
            {
                "times": [without["times"][i] for i in prefix],
                "p": [without["burn_p"][i] for i in prefix],
                "innovations": [[sinh(features[i][j]) for j in (4, 5)] for i in prefix],
                "sigma": track["range_sigma_m"],
            }
        )
        paid_index = with_range["times"].index(EARLY_TIME_S)
        paths = []
        for r in (without, with_range):
            first = next(
                (t for t, p in zip(r["times"], r["burn_p"], strict=True) if p >= HISTORICAL_ALARM), None
            )
            paths.append({"first": first, "error": r["error_m"]})
        truth.append(
            {
                "mode": without["mode"],
                "onset": without["onset_s"],
                "posterior": with_range["burn_p"][paid_index],
                "paths": paths,
            }
        )

    def pack(data):
        return json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")

    Path(path).write_text(
        _PAGE.replace("__PUBLIC__", pack(public)).replace(
            "__OUTCOMES__",
            pack({"tracks": truth, "threshold": HISTORICAL_ALARM, "choices": example["choices"]}),
        )
    )


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One slot, four satellites · Orbit Tracking Lab</title>
<style>
:root{--paper:#faf9f5;--ink:#132d38;--dim:#485f68;--line:#d0dad6;--green:#007568;--blue:#42649a;--wash:#edf4ef;--amber:#90512f}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.48 system-ui,-apple-system,sans-serif}main{margin:auto;max-width:1200px;padding:24px 5% 34px}
header,.band,.dispatch,.tabs,.result-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding-bottom:12px;border-bottom:1px solid var(--line);font-size:12px;color:var(--dim);letter-spacing:.06em}header b,.kicker{color:var(--green)}
h1{font:clamp(38px,5vw,65px)/1.05 Georgia,serif;letter-spacing:-.04em;margin:26px 0 10px}h2,h3,p{margin:0}.lede{max-width:820px;color:var(--dim);font-size:clamp(16px,1.7vw,20px)}
.band{margin:24px 0 14px;padding:11px 0;border-block:1px solid var(--line);font-size:13px;color:var(--dim)}.band strong{color:var(--ink)}.kicker{font-size:11px;font-weight:750;text-transform:uppercase;letter-spacing:.07em}
.tabs{justify-content:start;gap:14px;margin-bottom:14px}.tabs h2{font-size:19px;letter-spacing:-.025em}.tabs fieldset,fieldset.targets{border:0;margin:0;padding:0}.tabs label{font-size:13px;white-space:nowrap;margin-right:11px;cursor:pointer}
input{accent-color:var(--green)}:focus-visible{outline:3px solid var(--blue);outline-offset:3px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.card{border:1px solid var(--line);padding:12px 12px 13px;min-width:0;display:block;cursor:pointer}.card:has(input:checked){border-color:var(--green);box-shadow:inset 0 3px 0 var(--green);background:var(--wash)}.card:has(input:disabled){cursor:default}
.card-head{display:flex;align-items:center;justify-content:space-between;font-size:20px;font-weight:700;letter-spacing:-.025em}.card-head input{width:18px;height:18px}.chart{width:100%;height:auto;display:block;margin:8px 0 5px}.chart text{fill:var(--dim);font:10px system-ui,sans-serif}
.small,.caption{font-size:12px;color:var(--dim)}.prob{font-size:19px;color:var(--ink);font-variant-numeric:tabular-nums}.dot{color:var(--blue)}.dispatch{padding:15px 0;border-bottom:1px solid var(--line)}.dispatch p{max-width:620px;color:var(--dim);font-size:14px}
button{border:1px solid var(--green);padding:9px 17px;background:var(--green);color:white;font:600 14px system-ui,sans-serif;cursor:pointer}button:disabled{background:#dce4df;border-color:#dce4df;color:#556860;cursor:default}
[hidden]{display:none!important}.results{margin-top:23px}.result-head{align-items:flex-start}.result-head h2{font-size:24px;line-height:1.25;letter-spacing:-.025em;margin:3px 0 6px}.result-head p{max-width:760px;color:var(--dim)}.result-head button{background:transparent;color:var(--green)}
table{width:100%;border-collapse:collapse;line-height:1.35;font-size:14px;margin:12px 0 8px}th,td{border-bottom:1px solid var(--line);padding:9px 7px 9px 0;text-align:left;font-variant-numeric:tabular-nums}th{color:var(--dim);font-size:12px}tr.bought td:first-child{font-weight:750;color:var(--green)}
.outcomes-note,.counter{color:var(--dim);font-size:14px}.counter{padding:13px 0;border-bottom:1px solid var(--line)}summary{color:var(--green);font-weight:650;cursor:pointer}footer{margin-top:18px;color:var(--dim);font-size:12px}footer a{color:var(--green)}
.sr{position:absolute;width:1px;height:1px;clip-path:inset(50%);overflow:hidden}
@media(max-width:880px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:530px){main{padding:15px 4% 20px}header{font-size:10px}.band{gap:4px 14px}.grid{gap:8px}.card{padding:9px}.card-head{font-size:17px}.tabs{gap:4px}.prob{font-size:16px}.chart text{font-size:12px}.dispatch p{font-size:13px}th,td{font-size:12px;padding:7px 5px 7px 0}.result-head{gap:8px}}
</style></head><body><main>
<header><b>ORBIT TRACKING LAB</b><span>SHARED RADAR &nbsp;/&nbsp; INTERACTIVE REPLAY</span></header>
<h1>One slot, four satellites</h1><p class="lede">Four satellites will be visible to the same radar at second 90. The telescopes keep watching all four. Which track should get the only range measurement?</p>
<div class="band"><span><strong>90 s</strong> decision time</span><span><strong>4</strong> visible targets</span><span><strong id="budget">1</strong> radar slot remaining</span></div>
<div class="tabs"><h2>Optical evidence so far</h2><fieldset><legend class="sr">Chart type</legend><label><input type="radio" name="chart" value="p" checked>Burn probability</label><label><input type="radio" name="chart" value="innov">Angular innovations</label></fieldset></div>
<form id="choose"><fieldset class="targets"><legend class="sr">Choose one target for the 90-second radar appointment</legend><div id="cards" class="grid"></div></fieldset>
<div class="dispatch"><p id="axes">Each line shows the probability of a burn after each acquired optical reading. All charts use the same scale.</p><button id="buy" disabled>Use radar slot</button></div></form>
<section id="results" class="results" hidden aria-labelledby="title" tabindex="-1"><div class="result-head"><div><div class="kicker">After the purchase</div><h2 id="title"></h2><p id="return"></p></div><button id="reset" type="button">Restart this scene</button></div>
<div id="table"></div><p class="outcomes-note">Only the selected track received range. Optical readings continued on all four. Position error is measured one nominal revolution beyond the common 204 s cutoff. The same historical burn threshold is used in every comparison.</p>
<details class="counter" id="alternative"><summary>Compare unpurchased alternatives</summary><div id="alternatives"></div></details></section>
<span id="announce" class="sr" aria-live="polite"></span>
<footer>First validation scene, selected by order before scoring. One example illustrates the choice; the study evaluates every track across both held-out draws.</footer></main>
<script type="application/json" id="public">__PUBLIC__</script><script type="application/json" id="outcomes">__OUTCOMES__</script>
<script>
'use strict';
const el=id=>document.getElementById(id),pub=JSON.parse(el('public').textContent),name=i=>'Track '+String.fromCharCode(65+i);
const percent=x=>(100*x).toFixed(1)+'%',km=x=>(x/1000).toFixed(2)+' km';let selected=null,bought=null,style='p';
const colors=['#007568','#42649a'],causes=['Clean pass','One bad exposure','Spacecraft burn','Drifting optical track'];
function chart(d){
 const W=236,H=107,L=34,R=7,T=13,B=24,bottom=H-B;
 const a=style==='p'?0:-limit,b=style==='p'?1:limit,ys=y=>T+(b-y)*(bottom-T)/(b-a),xs=t=>L+t/90*(W-L-R);
 const ticks=style==='p'?[0,.5,1]:[-limit,0,limit];let inner='';
 ticks.forEach(v=>{const y=ys(v);inner+='<path d="M'+L+','+y+'H'+(W-R)+'" fill="none" stroke="#cfdad5"/><text x="'+(L-4)+'" y="'+(y+3)+'" text-anchor="end">'+(style==='p'?Math.round(v*100)+'%':v+'σ')+'</text>';});
 [0,45,90].forEach(t=>{inner+='<text x="'+xs(t)+'" y="'+(H-6)+'" text-anchor="'+(t===90?'end':t===0?'start':'middle')+'">'+t+' s</text>';});
 const traces=style==='p'?[d.p]:[d.innovations.map(x=>x[0]),d.innovations.map(x=>x[1])];
 traces.forEach((v,j)=>{const points=v.map((y,i)=>xs(d.times[i]).toFixed(2)+','+ys(y).toFixed(2)).join(' ');inner+='<polyline points="'+points+'" fill="none" stroke="'+colors[j]+'" stroke-width="2"'+(j?' stroke-dasharray="4 2"':'')+'/>';
 v.forEach((y,i)=>{inner+='<circle cx="'+xs(d.times[i])+'" cy="'+ys(y)+'" r="2" fill="'+colors[j]+'"/>';});});
 return '<svg class="chart" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+(style==='p'?'Burn probability':'Two angular innovations')+' over elapsed seconds">'+inner+'</svg>';
}
const limit=Math.max(2,Math.ceil(Math.max(...pub.flatMap(t=>t.innovations.flat().map(Math.abs)))/2)*2);
function showCards(){
 el('cards').innerHTML=pub.map((d,i)=>'<label class="card"><span class="card-head">'+name(i)+'<input type="radio" name="target" value="'+i+'" aria-label="'+name(i)+'"'+(i===selected?' checked':'')+(bought!==null?' disabled':'')+'></span>'+chart(d)+'<span class="small">Last burn probability</span><br><b class="prob">'+percent(d.p.at(-1))+'</b><br><span class="small">Offered range precision: '+d.sigma.toFixed(0)+' m (1σ)</span></label>').join('');
 el('axes').textContent=style==='p'?'Each line shows the probability of a burn after each acquired optical reading. All charts use the same scale.':'Two optical channels: solid green and dashed blue. Each point is the observed minus predicted angle in units of predicted standard deviation.';
 el('buy').disabled=selected===null||bought!==null;el('buy').textContent=bought===null?'Use radar slot':'Slot assigned to '+name(bought);el('budget').textContent=bought===null?'1':'0';
}
function alarm(t,first){
 if(first===null)return t.mode===2?'Missed burn':'No alarm';
 if(t.mode!==2)return 'False alarm at '+first.toFixed(0)+' s';
 return first<=t.onset?'Premature alarm':(first-t.onset).toFixed(1)+' s after burn';
}
function outcomeTable(body,head){return '<table><thead><tr>'+head.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+body+'</tbody></table>';}
function reveal(){
 const D=JSON.parse(el('outcomes').textContent),chosen=D.tracks[bought],prior=pub[bought].p.at(-1);
 el('title').textContent=name(bought)+' received the range at 90 seconds.';
 el('return').textContent='Its estimated burn probability went from '+percent(prior)+' before the range to '+percent(chosen.posterior)+' after it. Simulation truth is now shown below.';
 el('table').innerHTML=outcomeTable(D.tracks.map((t,i)=>{const p=t.paths[Number(i===bought)];return '<tr'+(i===bought?' class="bought"':'')+'><td>'+name(i)+(i===bought?' · radar':'')+'</td><td>'+causes[t.mode]+'</td><td>'+alarm(t,p.first)+'</td><td>'+km(p.error)+'</td></tr>';}).join(''),['Track','Hidden cause','First alarm','Position error']);
 el('alternatives').innerHTML=outcomeTable(D.tracks.map((t,i)=>'<tr><td>'+name(i)+'</td><td>'+alarm(t,t.paths[0].first)+'</td><td>'+alarm(t,t.paths[1].first)+'</td><td>'+km(t.paths[0].error)+' → '+km(t.paths[1].error)+'</td></tr>').join(''),['If chosen','Without radar','With radar','Position error, without → with'])+'<p>These are separate counterfactual replays; each can buy only one target. Round robin chose '+name(D.choices['round-robin'])+', the highest-probability rule '+name(D.choices.posterior)+', the information rule '+name(D.choices.information)+', and the GRU '+name(D.choices.gru)+'.</p>';
 el('results').hidden=false;el('results').focus({preventScroll:true});el('results').scrollIntoView({block:'nearest'});el('announce').textContent='Radar assigned to '+name(bought)+'. Simulation outcomes revealed.';
}
el('cards').addEventListener('change',e=>{if(e.target.name==='target'&&bought===null){selected=Number(e.target.value);el('buy').disabled=false;}});
document.querySelectorAll('input[name=chart]').forEach(r=>r.addEventListener('change',()=>{style=r.value;showCards();}));
el('choose').addEventListener('submit',e=>{e.preventDefault();if(selected===null||bought!==null)return;bought=selected;showCards();reveal();});
el('reset').addEventListener('click',()=>{selected=null;bought=null;el('results').hidden=true;el('alternative').open=false;el('table').replaceChildren();el('alternatives').replaceChildren();el('title').textContent='';el('return').textContent='';el('announce').textContent='Same scene reset. One radar slot available.';showCards();document.querySelector('input[name=target]').focus();});
showCards();
</script></body></html>"""
