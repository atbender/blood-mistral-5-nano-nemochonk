"""Build a dependency-free visualization from audited paired samples."""
import argparse
import json
from statistics import median
from pathlib import Path


def chart(source):
    result = json.loads(source.read_text())
    payload = []
    for row in result:
        record = [row["workload"],row["streams"],row["trials"]]
        for key in ("ttft_ms","wall_tps","decode_tps"):
            m = row["metrics"][key]
            ratio = median(b/a for a,b in zip(m["stock_raw"],m["blood_raw"]))
            record.append([m["stock"],m["blood"],ratio,m["wins"]])
        payload.append(record)
    return TEMPLATE.replace("__DATA__",json.dumps(payload).replace("<","\\u003c"))


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mia + Blood and Mia on GB10</title>
<style>
:root{color-scheme:light dark;--ink:var(--foreground,CanvasText);--dim:var(--muted-foreground,GrayText);
--stone:var(--chart-2,#808ba4);--fast:var(--chart-1,#cc4e62);--line:var(--border,#80808044)}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);font:14px/1.4 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
main{margin:auto;max-width:800px}
header,nav,.caption,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
header{justify-content:space-between}
nav{gap:3px}
button{font:inherit;font-size:13px;background:transparent;border:1px solid transparent;border-radius:var(--radius,7px);padding:5px 9px;color:var(--dim);cursor:pointer}
button[aria-pressed=true]{background:var(--secondary,#80808022);border-color:var(--line);color:var(--ink);font-weight:600}
button:focus-visible{outline:2px solid var(--ring,currentColor)}
.legend{font-size:12px;gap:14px}
.legend span{display:flex;align-items:center;gap:6px}
i{display:inline-block;width:9px;height:9px;border-radius:2px;background:var(--stone)}
i.b,.bar.b{background:var(--fast)}
.caption{font-size:12px;color:var(--dim);justify-content:space-between;margin:14px 0 1px}
.row{display:grid;grid-template-columns:90px 1fr 85px;align-items:center;gap:12px;border-top:1px solid var(--line);padding:10px 0;min-height:59px}
.label{font-weight:550;font-size:13px}
.pair{display:grid;gap:5px}
.item{display:grid;align-items:center;grid-template-columns:1fr 56px;gap:6px}
.bar{background:var(--stone);height:9px;border-radius:2px;min-width:1px}
.value,.delta{font-family:var(--font-mono,ui-monospace,monospace);text-align:right;font-size:12px;line-height:1.25}
.delta{font-size:14px;font-weight:650}
small{display:block;font:11px/1.5 var(--font-sans,system-ui);color:var(--dim)}
p{font-size:12px;line-height:1.5;margin:6px 0;color:var(--dim)}
@media(max-width:490px){.row{grid-template-columns:66px 1fr 62px;gap:6px}.item{grid-template-columns:1fr 48px}.value{font-size:11px}.label{font-size:12px}.delta{font-size:13px}button{padding:4px 6px;font-size:12px}.legend{font-size:11px}}
</style>
</head>
<body>
<main>
<header>
<nav aria-label="Metric"><button data-mode="0">First token</button><button data-mode="1">Throughput</button><button data-mode="2">Decode only</button></nav>
<div class="legend"><span><i></i>Mia</span><span><i class="b"></i>Mia + Blood</span></div>
</header>
<div class="caption"><span id="units"></span><span>Paired change</span></div>
<div id="rows" aria-live="polite"></div>
<p id="note"></p>
</main>
<script>
const data=__DATA__;
const rows=document.querySelector("#rows");
function element(name,cls,text){
 const el=document.createElement(name);el.className=cls;
 if(text!=null)el.textContent=text;
 return el;
}
function draw(mode){
 document.querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(+b.dataset.mode===mode)));
 const latency=mode===0;
 const labels=latency?[["prose",1,"Chat"],["ctx128",1,"128"],["ctx512",1,"512"],["ctx1024",1,"1,024"],["prefill",1,"4,096"]]:
  [1,2,4,8].map(n=>["prose",n,n===1?"1 stream":n+" streams"]);
 const entries=labels.flatMap(([k,n,label])=>{
   const r=data.find(x=>x[0]===k && x[1]===n);
   return r?[[label,r[2],...r[3+mode]]]:[];
 });
 const max=Math.max(...entries.flatMap(r=>r.slice(2,4)));
 rows.replaceChildren();
 document.querySelector("#units").textContent=latency?"Prompt tokens · median ms · lower is faster":"Median tokens/s · higher is faster";
 for(const [label,N,mia,blood,ratio,wins] of entries){
  const row=element("div","row");
  const tag=element("div","label",label);
  tag.append(element("small","",latency?(label==="Chat"?"45–46 tokens":"tokens"):(label==="1 stream"?"192 each":"128 each")));
  row.append(tag);
  const pair=element("div","pair");
  for(const [v,c,name] of [[mia,"a","Mia"],[blood,"b","Mia + Blood"]]){
   const item=element("div","item"), bar=element("div","bar "+c);
   bar.style.width=(v/max*100)+"%";
   const text=element("div","value",v.toFixed(1));
   item.setAttribute("aria-label",name+" "+v.toFixed(2));
   item.append(bar,text);pair.append(item);
  }
  row.append(pair);
  const change=100*(ratio-1);
  const delta=element("div","delta",(change<0?"−":"+")+Math.abs(change).toFixed(1)+"%");
  delta.append(element("small","",wins+"/"+N+" wins"));row.append(delta);rows.append(row);
 }
 document.querySelector("#note").textContent="NemoChonk 95B · GB10 · greedy · MTP 3 · no cached tokens. "+
 (latency?"One stream. Chat uses the short prose prompt.":(mode===1?"Aggregate prose throughput includes prompt processing.":"Aggregate prose throughput after the first token."))+
 " Changes use matched trials, so they can differ from ratios of the two medians.";
}
document.querySelectorAll("button").forEach(b=>b.onclick=()=>draw(+b.dataset.mode));
draw(1);
</script>
</body></html>"""


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    args.out.write_text(chart(args.source))
