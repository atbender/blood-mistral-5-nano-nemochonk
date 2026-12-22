"""Check sequence, arm transitions, request digests, time intervals and token counters.

The control repeats Mia on each single-stream input. A step is one scheduler
cycle, which may propose a different number of tokens each time.
"""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from compare import compare, display, read


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(value, why):
    if not value:
        raise ValueError(why)


def audit(root,write=True):
    if not __debug__:
        raise RuntimeError("run without -O to retain data checks")
    events = load(root/"sequence.jsonl")
    log = (root/"engine.log").read_text()
    expected = [arm[0] for arm,_,n,*_ in events for _ in range(n)]
    observed = re.findall(r"^AB arm=([AB])$",log,re.M)
    require(expected==observed,"engine dispatch order mismatch")
    require("Blood first dispatch slot=1 " in log,"no Blood kernels")
    datasets = {}
    for arm in ("A","B","A2"):
        path = root/f"{arm}.jsonl"
        raw = load(path)
        require("health" in raw[0],"missing health record")
        actual = [(x["kind"],x["streams"],x["trial"],x["tokens"]) for x in raw[1:]]
        want = [(kind,n,trial,count) for name,kind,n,trial,count,_ in events if arm==name]
        require(actual==want,f"incomplete {arm}")
        for row in raw[1:]:
            reqs = row["requests"]
            require(all(r["cached_tokens"]==0 for r in reqs), "cache hit")
            require(all(r["mtp_cycles"]>0 for r in reqs), "no decode cycles")
            elapsed = max(r["end"] for r in reqs)-min(r["start"] for r in reqs)
            require(math.isclose(row["server_tokens"]/elapsed,row["wall_tps"]), "invalid wall tps")
            require(sum(r["generated_tokens"] for r in reqs)==row["server_tokens"],"token count")
        datasets[arm] = read(path)
    a,b,a2 = (datasets[k] for k in ("A","B","A2"))
    controls = {k:r for k,r in a.items() if k[1]==1}
    main = compare(a,b)
    control = compare(controls,a2)
    for rows,base,alt in [(main,a,b),(control,controls,a2)]:
        for res in rows:
            trials = [key for key in sorted(base) if key[:2]==(res["workload"],res["streams"])]
            require(len(trials)==len({key[2] for key in base}),"missing trial")
            if res["streams"]==1:
                def per_cycle(data):
                    rates = []
                    for key in trials:
                        r = data[key]["requests"][0]
                        rates.append(r["decode_ms"]/r["mtp_cycles"])
                    return rates
                x,y = per_cycle(base),per_cycle(alt)
                res["metrics"]["ms_per_cycle"] = dict(stock=median(x),blood=median(y),
                    median_ratio=median(p/q for p,q in zip(x,y)),wins=sum(p>q for p,q in zip(x,y)),
                    stock_raw=x,blood_raw=y)
    print("A vs B, wall includes the full uncached prompt")
    display(main)
    print("A vs A2, repeated original kernels")
    display(control)
    for name,rows in [("compare",main),("control",control)]:
        if write:
            (root/f"{name}.json").write_text(json.dumps(rows,indent=2)+"\n")
        else:
            require(rows==json.loads((root/f"{name}.json").read_text()),"summary changed")
        for r in rows:
            if r["streams"]==1:
                step = r["metrics"]["ms_per_cycle"]
                print(f"{name:7} {r['workload']:8} ms/cycle {step['stock']:.3f} / {step['blood']:.3f}  "
                      f"{step['median_ratio']:.4f}x  {step['wins']}/{r['trials']}")
    print(f"Verified {len(events)} batches, {len(expected)} requests including warmups,"
          f" {sum(r['total_generated'] for r in main)} generated tokens per measured arm.")
    return main,control


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    audit(parser.parse_args().root)
