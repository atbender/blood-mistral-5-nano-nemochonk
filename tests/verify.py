"""Audit the distributed measurements using just Python's standard library."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path

from audit import audit, load, require
from chart import chart
from compare import compare, read
from summary import summarize

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/"evidence"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(path):
    rows = read(path)
    require(len(rows)>0,"empty panel")
    for r in rows.values():
        requests = r["requests"]
        end = max(q["end"] for q in requests)
        wall = end-min(q["start"] for q in requests)
        decoding = end-min(q["first"] for q in requests)
        require(math.isclose(r["wall_tps"],r["server_tokens"]/wall),"bad wall time")
        require(math.isclose(r["decode_tps"],r["streams"]*(r["tokens"]-1)/decoding),"bad decode time")
        for q in requests:
            require(math.isclose(q["ttft_ms"],1000*(q["first"]-q["start"])),"bad TTFT")
            require(len(q["input_sha"])==len(q["output_sha"])==64,"missing digest")
            require(q["cached_tokens"]==0,"unexpected prefix reuse")
    return rows


def comparison(directory,left,right,summary,expected,trials):
    rows = compare(measure(directory/left),measure(directory/right))
    require(rows==json.loads((directory/summary).read_text()), f"bad {summary}")
    require(sum(r["total_generated"] for r in rows)==expected,"wrong token count")
    require(all(r["trials"]==trials for r in rows),"wrong number of repetitions")
    return rows


def main():
    require(__debug__,"run Python without -O")
    manifest = EVIDENCE/"SHA256SUMS"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            expected,file = line.split("  ",1)
            require(digest(EVIDENCE/file)==expected,f"file changed: {file}")
    for name in ("initial","paired-1","paired-2","release"):
        h = json.loads((EVIDENCE/name/"restored.json").read_text())
        require(h["status"]=="ok" and h["max_slots"]==8 and h["vision"] and
                h["max_seq_len"]==524288 and h["device"]=="NVIDIA GB10","restoration failed")
    comparison(EVIDENCE/"initial","stock.jsonl","experimental.jsonl","compare.json",20560,5)
    for name,token_count in [("paired-1",18816),("paired-2",19712)]:
        with contextlib.redirect_stdout(io.StringIO()):
            rows,_ = audit(EVIDENCE/name,write=False)
        require(sum(r["total_generated"] for r in rows)==token_count,"incomplete paired sample")
        print(f"{name} verified {len(rows)} workloads, {token_count} generated tokens per arm")

    d = EVIDENCE/"release"
    sha = {}
    for line in (d/"binaries.sha256").read_text().splitlines():
        signature,path = line.split("  ",1)
        if path.startswith("tests/"):
            require(digest(ROOT/path)==signature,f"test protocol changed: {path}")
        sha[path]=signature
    for line in (d/"engine.sha256").read_text().splitlines():
        signature,path = line.split("  ",1)
        if path in sha:
            require(signature==sha[path],"different release artifacts")
    log = (d/"engine.log").read_text()
    for op in ("slots=12,13,15,16","slot=14 ","slot=1 ","slot=7 "):
        require(op in log,f"missing launch {op}")
    require("AB arm=" not in log,"expected the standalone build")

    regular = comparison(d,"panel-stock.jsonl","panel.jsonl","compare.json",19712,8)
    holdout = comparison(d,"holdout-stock.jsonl","experimental.jsonl","holdout.json",16880,5)
    require(len(regular)==11 and len(holdout)==5,"missing workload")
    x,y = load(d/"holdout-answers.jsonl"),load(d/"answers.jsonl")
    require(len(x)==len(y)==4,"incomplete answer panel")
    require(all(a["question"]==b["question"] and a["target"]==b["target"] for a,b in zip(x,y)),
            "answer tasks differ")
    require(all(a["correct"] and b["correct"] and a["final_sha"]==b["final_sha"]
                for a,b in zip(x,y)),"unexpected answer result")
    smoke=json.loads((d/"chat-smoke.json").read_text())
    require(smoke["answer"]==smoke["expected"]=="42" and smoke["status"]=="ok","restored chat")
    print("Answer checks",sum(q["correct"] for q in x),sum(q["correct"] for q in y),"out of 4")
    total = sum(r["trials"] for r in regular+holdout)
    wins = sum(r["metrics"]["ttft_ms"]["wins"] for r in regular+holdout)
    print(f"Standalone comparisons verified {total} pairs, {wins} first-token wins")
    require(chart(d/"compare.json")== (ROOT/"benchmark.html").read_text(),"stale chart")

    for file in ("final-embed.log","final-chain.log"):
        checks = [json.loads(s) for s in (EVIDENCE/"gpu"/file).read_text().splitlines()
                  if s.startswith("{") and '"check"' in s]
        require(len(checks)==(308 if file=="final-embed.log" else 7) and
                all(r["mismatches"]==0 and r["elements"]>0 for r in checks),file)
        print(f"{file} verified {len(checks)} checks")
    for scope,tools in [("sanitizer",["memcheck","initcheck","synccheck","racecheck"]),
                        ("chain",["memcheck","synccheck"])]:
        for tool in tools:
            log=(EVIDENCE/"gpu"/f"{scope}-{tool}.log").read_text()
            expected="0 hazards displayed (0 errors, 0 warnings)" if tool=="racecheck" else "ERROR SUMMARY: 0 errors"
            require(expected in log,f"{scope}-{tool} failed")
    print("Six Compute Sanitizer records are clean")
    raw = sorted((EVIDENCE/"gpu").glob("*.jsonl"))
    require(len(raw)==8,"incomplete kernel panel")
    for path in raw:
        modules = {r["module"]:r["sha256"] for r in load(path) if "module" in r}
        require(modules.get("build/kernels.ptx")==sha["build/kernels.ptx"],f"PTX mismatch {path}")
    result = io.StringIO()
    with contextlib.redirect_stdout(result):
        summarize(raw)
    print(result.getvalue().splitlines()[-1])


if __name__=="__main__":
    main()
