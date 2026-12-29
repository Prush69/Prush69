"""Build the offline position explorer using only the standard library."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("case", "first", "middle", "last", "sorted", "alternating")


def read_cases(path: Path) -> list[list[int]]:
    if not path.exists():
        return []
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or sorted(reader.fieldnames) != sorted(FIELDS):
            raise ValueError(f"Expected reader columns {FIELDS}")
        for i, row in enumerate(reader, 2):
            if None in row or any(row[k] not in ("0", "1") for k in FIELDS[1:]):
                raise ValueError(f"Expected five binary outcomes at line {i}")
            key = int(row["case"])
            if key in seen:
                raise ValueError(f"Repeated case {key} at line {i}")
            seen.add(key)
            rows.append([key, *(int(row[k]) for k in FIELDS[1:])])
    if not rows:
        raise ValueError("Empty reader CSV")
    return rows


def build(results: Path, destination: Path) -> None:
    def read(name):
        return json.loads((results / name).read_text(encoding="utf-8"))

    data = {"r": read("ranking.json"), "a": read("audit.json"),
            "c": read_cases(results / "reader.csv")}
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    html = TEMPLATE.replace("__PAYLOAD__", payload)
    if len(html.encode("utf-8")) >= 100_000:
        raise ValueError("Explorer exceeds 100 KB")
    destination.write_text(html, encoding="utf-8")
    print(f"Built {destination.name} with {len(data['c'])} paired reader cases")


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Position Lab · Evidence explorer</title>
<style>
:root{--ink:#152f34;--muted:#485f60;--bg:#f6f5ee;--paper:#fffefa;--line:#d2dad2;
--teal:#006e61;--mint:#d2eee1;--rust:#a23e20;--sand:#fbe5d5;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.52 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header{width:min(1080px,92%);margin:auto}header,.row,.controls{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding:22px 0;border-bottom:1px solid var(--line)}nav{display:flex;gap:18px;font-size:14px}
a{color:var(--teal);text-underline-offset:4px}a:not(:hover){text-decoration:none}
h1,h2,h3,p{margin:0}h1,h2{font-family:Georgia,serif;font-weight:400;letter-spacing:-.035em;line-height:1.1}
h1{font-size:clamp(38px,6vw,72px);max-width:830px;margin:14px 0 16px}
h2{font-size:clamp(30px,4vw,44px);margin:8px 0 12px}h3{font-size:18px;margin-bottom:6px}
p{color:var(--muted);max-width:75ch}.hero{padding:52px 0 42px}.hero p{font-size:18px}
.brand,.tag{font:700 12px/1.5 var(--mono);text-transform:uppercase;letter-spacing:.11em;color:var(--teal)}
.brand{display:flex;align-items:center;gap:10px;color:var(--ink);font-size:15px}
.brand i{display:block;width:37px;height:20px;border-inline:8px solid var(--teal);background:linear-gradient(to right,transparent 36%,#91baab 36% 64%,transparent 64%)}
section{border-top:1px solid var(--line);padding:36px 0 44px}
button,select{border:1px solid #afbeb8;color:var(--ink);font:inherit;font-size:14px;font-weight:600;background:var(--paper);border-radius:6px;cursor:pointer;padding:9px 13px}
button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
button:hover,select:hover{border-color:var(--teal)}:focus-visible{outline:3px solid #e07436;outline-offset:3px}
.controls{justify-content:flex-start;gap:6px}label{font-size:14px;color:var(--muted);display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.panel{padding:26px;border:1px solid var(--line);border-radius:14px;background:var(--paper);margin:20px 0 12px}
.grid>*{min-width:0}.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:32px}.dark{background:var(--ink);color:#fff;padding:21px 24px;border-radius:10px}
.dark p,.dark .tag{color:#d3e6dd}.dark strong{display:block;font:normal 44px/1.25 Georgia,serif;margin:8px 0}
.small,small{font-size:14px;line-height:1.55;color:var(--muted)}.space{margin-top:20px}
.slots{display:grid;gap:3px;margin:7px 0 14px}.slot{font:12px/34px var(--mono);text-align:center;background:#edf0e9;border-radius:3px;color:var(--muted)}
.edge{background:var(--teal);color:white;font-weight:700}
.bar{display:grid;grid-template-columns:110px 1fr 72px;align-items:center;gap:9px;font-size:14px;margin:12px 0}
.bar b{text-align:right}.track{height:14px;background:#e8ece6;border-radius:3px;overflow:hidden}.fill{height:100%;background:var(--teal)}.grey .fill{background:#68858c}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;text-align:right}
th,td{padding:12px 9px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left;padding-left:0}
th{color:var(--muted);font-weight:600}thead th{font-size:13px}tbody tr:last-child td,tbody tr:last-child th{border:0}
.plus,.minus,.bit{display:inline-block;border-radius:4px;padding:3px 8px;font-weight:600;background:var(--mint);color:var(--teal)}
.minus{background:var(--sand);color:var(--rust)}.bit{font:600 13px var(--mono);background:#edf0e9;color:#63716c}
#matrix{max-height:420px}#matrix thead th{position:sticky;top:0;background:var(--paper)}
#matrix td{padding-block:7px}.key{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#filters{padding-bottom:12px;border-bottom:1px solid var(--line);margin-bottom:12px}
code{font:13px var(--mono);background:#edf0e9;padding:4px;border-radius:4px}
footer{padding:18px 0 36px;border-top:1px solid var(--line)}
@media(max-width:760px){.grid{grid-template-columns:1fr;gap:20px}.panel{padding:16px}.hero{padding:32px 0}
section{padding:25px 0}.bar{grid-template-columns:90px 1fr 61px;gap:6px;font-size:13px}
.slots{gap:1px}.slot{font-size:10px}.dense .slot{font-size:0;height:24px}.dark strong{font-size:38px}
nav{gap:12px}.controls{margin-bottom:4px}select{max-width:100%}}
@media print{nav,.controls,#filters{display:none}.scroll,#matrix{overflow:visible;max-height:none}.panel{break-inside:avoid}*{print-color-adjust:exact}}
</style>
</head>
<body>
<header><div class="brand"><i aria-hidden="true"></i> Position Lab</div>
<nav aria-label="Experiments"><a href="#placement">Placement</a><a href="#reader">Reader</a><a href="#audit">Scoring</a></nav></header>
<main>
<div class="hero"><div class="tag">Lost in the Middle / NaturalQuestions</div>
<h1>Where does the evidence land?</h1>
<p>Follow a supporting passage from its rank in a candidate set to the answer a reader extracts and the score that answer receives.</p></div>
<section id="placement">
<div class="row"><div><div class="tag">01 / Evidence placement</div><h2>Two ways to order the same passages</h2></div>
<div class="controls" id="sizes" role="group" aria-label="Passages per question"></div></div>
<p>BM25 ranks the passages using only their text and the question. The alternating layout puts the two highest ranks at opposite ends. Does that move more gold passages to an edge?</p>
<div class="panel"><div class="grid"><div><h3>Rank at each prompt position</h3>
<p class="small">Read left to right. The dark slots are the first and last passages.</p>
<div id="layouts" class="space"></div><div id="bars"></div></div>
<div class="dark" id="change" aria-live="polite"></div></div>
<div class="scroll space"><table aria-label="Reranking hit rates"><thead><tr><th>Gold passage</th><th>Query overlap</th><th>BM25</th><th>Paired Δ (pp)</th><th>95% CI (pp)</th></tr></thead><tbody id="hits"></tbody></table></div>
</div>
<p id="foot" class="small"></p>
</section>
<section id="reader">
<div class="tag">02 / Reader outcomes</div><h2>Which answers changed?</h2>
<div id="pending"><p>No paired reader file was available at build time. The placement and scoring experiments are independent of this panel.</p></div>
<div id="loaded" hidden>
<p id="setup"></p><p class="small space">Each passage contributes up to 145 WordPieces. A match requires a complete normalized answer token sequence within the extracted span. <a href="docs/reader.md">Reader protocol ↗</a></p>
<div class="panel"><div class="grid"><div><h3>Answer match rate</h3><div id="scores"></div></div>
<div><h3>Paired changes</h3><label>Compare <select id="contrast" aria-label="Paired comparison">
<option value="4,5">Sorted → alternating</option><option value="2,1">Middle → first</option><option value="2,3">Middle → last</option>
<option value="1,3">First → last</option></select></label>
<div id="pair" class="space" aria-live="polite"></div></div></div>
<div id="filters" class="row space"><label>Filter rows <select id="pattern">
<option value="all">All cases</option><option value="gain">Gained a match</option><option value="loss">Lost a match</option>
<option value="changed">Changed either way</option><option value="same">Unchanged</option>
<option value="edge">Both ends pass, middle fails</option><option value="mixed">Position-sensitive</option>
<option value="perfect">All five pass</option><option value="zero">All five fail</option></select></label>
<div class="key small"><span class="plus">1</span> Match <span class="bit">0</span> Miss</div></div>
<div class="row small"><span id="count" role="status"></span><span>Summary above uses all cases.</span></div>
<div class="scroll" id="matrix"><table aria-label="Reader cases"><thead><tr><th>Case</th><th>First</th><th>Middle</th><th>Last</th><th>Sorted</th><th>Alternating</th><th>Change</th></tr></thead><tbody id="cases"></tbody></table></div>
</div>
<p class="small">Each row contributes one question. Five variants of the same question are dependent. These sample percentages do not establish a general effect across models or prompts. A text match alone cannot verify that the reader used the evidence.</p>
</div>
</section>
<section id="audit">
<div class="tag">03 / Scoring audit</div><h2>Can a distractor pass the grader?</h2>
<p id="auditIntro"></p>
<div class="panel"><div class="grid"><div><h3>Passages that earned credit</h3>
<div class="scroll"><table aria-label="Negative control"><thead><tr><th>Scoring rule</th><th>Hits</th><th>Rate</th></tr></thead><tbody id="rules"></tbody></table></div></div>
<div><h3>Inspect a match</h3><select id="example" aria-label="Example type"><option value="partial_only">Partial match</option>
<option value="empty_only">Empty normalized alias</option><option value="whole_tokens">Whole tokens</option></select>
<div id="witness" class="space small"></div></div></div></div>
<p class="small">This control uses long passages. Its hit rate cannot estimate how frequently short model answers receive undeserved credit. Token boundaries can also reject legitimate variants such as plurals.</p>
</section>
<footer class="small">Offline snapshot · NaturalQuestions-Open · Liu et al., TACL 2024 · Rebuild with <code>python tools/explorer.py</code></footer>
</main>
<script>
const {r,a,c}=__PAYLOAD__;
const el=id=>document.getElementById(id), fmt=n=>n.toLocaleString('en-US');
const pct=x=>(x*100).toFixed(2)+'%', signed=x=>(x>0?'+':'')+(x*100).toFixed(2);
const ci=x=>x.ci95.map(v=>(v*100).toFixed(2)).join(' to ');
const bar=(name,value,gray=false)=>'<div class="bar '+(gray?'grey':'')+'"><span>'+name+'</span><div class="track"><div class="fill" style="width:'+pct(value)+'"></div></div><b>'+pct(value)+'</b></div>';
function slots(name,order){
 return '<div class="small">'+name+' · ranks '+order[0]+' and '+order.at(-1)+' at the edges</div><div class="slots '+(order.length>20?'dense':'')+'" style="grid-template-columns:repeat('+order.length+',1fr)">'+order.map((v,i)=>'<span class="slot '+(i===0||i===order.length-1?'edge':'')+'" title="Slot '+(i+1)+', rank '+v+'">'+v+'</span>').join('')+'</div>';
}
function place(size){
 const {questions:n,metrics:m}=r.by_size[size],d=m.alternating_minus_sorted_edge;
 const order=Array.from({length:+size},(_,i)=>i+1);
 const alt=order.filter(v=>v%2).concat(order.filter(v=>v%2===0).reverse());
 for(const b of el('sizes').children)b.setAttribute('aria-pressed',String(b.value===size));
 el('layouts').innerHTML=slots('Sorted',order)+slots('Alternating',alt);
 el('bars').innerHTML=bar('Sorted edge',m.bm25_sorted_edge.estimate,true)+bar('Alternating',m.bm25_alternating_edge.estimate);
 el('change').innerHTML='<div class="tag">Edge exposure / '+size+' passages</div><strong>'+signed(d.estimate)+' pp</strong><p>95% paired interval · '+ci(d)+' pp</p><p class="space">'+fmt(d.gained)+' questions gained edge placement and '+fmt(d.lost)+' lost it. The net change was '+fmt(d.count_or_net)+' out of '+fmt(n)+' questions.</p><p class="space small">This measures where the gold passage lands. Reader accuracy is evaluated separately.</p>';
 el('hits').innerHTML=[1,2].map(k=>{let v=m['bm25_minus_overlap_top'+k];return '<tr><th>Hit@'+k+'</th><td>'+pct(m['overlap_top'+k].estimate)+'</td><td>'+pct(m['bm25_top'+k].estimate)+'</td><td>'+signed(v.estimate)+'</td><td>'+ci(v)+'</td></tr>'}).join('');
 el('foot').textContent='Hit@k counts questions with the gold passage in the top k. Alternating edge exposure equals BM25 Hit@2 by design. Each size uses the same '+fmt(n)+' questions. Pointwise 95% intervals use '+fmt(r.bootstrap.draws)+' paired bootstrap samples. Changes use percentage points (pp) before rounding.';
}
for (const n of Object.keys(r.by_size)){let b=document.createElement('button');b.textContent=n+' docs';b.value=n;b.onclick=()=>place(n);el('sizes').append(b)}
place('20');
function reader(){
 const [i,j]=el('contrast').value.split(',').map(Number), diff=x=>x[j]-x[i], mode=el('pattern').value;
 const up=c.filter(x=>diff(x)>0).length,down=c.filter(x=>diff(x)<0).length;
 el('pair').innerHTML='<span class="plus">'+up+' gained</span> <span class="minus">'+down+' lost</span><p class="space">'+(c.length-up-down)+' unchanged · '+signed((up-down)/c.length)+' pp net</p>';
 const filtered=c.filter(x=>({all:true,gain:diff(x)>0,loss:diff(x)<0,changed:diff(x)!==0,same:diff(x)===0,edge:x[1]&&!x[2]&&x[3],mixed:new Set(x.slice(1,4)).size>1,perfect:x.slice(1).every(Boolean),zero:!x.slice(1).some(Boolean)})[mode]);
 el('count').textContent=filtered.length+' of '+c.length+' paired cases';
 el('cases').innerHTML=filtered.map(x=>'<tr><th>'+x[0]+'</th>'+x.slice(1).map(v=>'<td><span class="'+(v?'plus':'bit')+'">'+v+'</span></td>').join('')+'<td>'+(diff(x)>0?'Gain':diff(x)<0?'Loss':'—')+'</td></tr>').join('')||'<tr><td colspan="7">No cases match this filter.</td></tr>';
 el('matrix').scrollTop=0;
}
if(c.length){
 el('pending').hidden=true;el('loaded').hidden=false;
 el('setup').textContent=fmt(c.length)+' eligible questions from the 10-document file were evaluated with BERT-Tiny. Each input contains three passages. First, middle and last control where the known evidence goes. Sorted and alternating use text-only BM25 ranks. The selector above changes only the placement analysis.';
 el('scores').innerHTML=['First','Middle','Last','Sorted','Alternating'].map((v,i)=>bar(v,c.reduce((s,x)=>s+x[i+1],0)/c.length,i<3)).join('');
 el('contrast').onchange=reader;el('pattern').onchange=reader;reader();
}
el('auditIntro').textContent='For '+fmt(a.cases)+' questions in the 10-document set, the first non-gold passage body was submitted as a prediction. Three increasingly strict scoring rules were applied without model inference.';
el('rules').innerHTML=[['upstream','Published substring'],['nonempty','Exclude empty aliases'],['whole_tokens','Require whole tokens']].map(([k,n])=>'<tr><th>'+n+'</th><td>'+a.hits[k]+'</td><td>'+a.percent[k].toFixed(3)+'%</td></tr>').join('');
function witness(){
 const box=el('witness'),k=el('example').value;box.replaceChildren();
 for (const x of a.examples[k]){
 const p=document.createElement('p');p.textContent=x.case+' · '+(k==='empty_only'?'An alias normalizes to an empty string and matches every prediction.':'“'+x.alias+'” matches “'+x.witness+'”');box.append(p)}
}
el('example').onchange=witness;witness();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "dashboard.html")
    args = parser.parse_args()
    build(args.results, args.out)
