"""Pair by workload, stream count, trial and full input digest."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def read(path):
    data = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if "health" in row:
            h = row["health"]
            assert (h["device"],h["max_seq_len"],h["max_slots"],h["kv_capacity_tokens"]) == ("NVIDIA GB10",524288,8,4194304)
            continue
        if row["kind"] == "warmup":
            continue
        key = (row["kind"],row["streams"],row["trial"])
        assert key not in data
        assert len(row["requests"]) == row["streams"]
        assert row["server_tokens"] == row["tokens"]*row["streams"]
        for req in row["requests"]:
            assert req["generated_tokens"] == row["tokens"] and req["done"]
            assert req["start"] <= req["first"] <= req["end"]
        data[key] = row
    return data


def compare(stock, flow):
    if set(stock) != set(flow) or not flow:
        raise ValueError(f"unpaired results {set(stock)^set(flow)}")
    groups = defaultdict(list)
    for key in sorted(flow):
        a,b = stock[key],flow[key]
        assert [r["input_sha"] for r in a["requests"]] == [r["input_sha"] for r in b["requests"]]
        assert a["tokens"] == b["tokens"]
        groups[key[:2]].append((a,b))

    results = []
    for (kind,n),pairs in groups.items():
        pairs_outputs = [(l,r) for a,b in pairs for l,r in zip(a["requests"],b["requests"])]
        mismatches = sum(l["output_sha"] != r["output_sha"] for l,r in pairs_outputs)
        cached = [sum(p[i]["cached_tokens"] for p in pairs_outputs) for i in [0,1]]
        metrics = {}
        for field in ["wall_tps","decode_tps","ttft_ms","prefill_ms"]:
            def score(r):
                return r[field] if field in r else median(req[field] for req in r["requests"])
            av = [score(a) for a,_ in pairs]
            bv = [score(b) for _,b in pairs]
            ratios = [b/a if field.endswith("_tps") else a/b for a,b in zip(av,bv)]
            metrics[field] = dict(stock=median(av),blood=median(bv),median_ratio=median(ratios),
                                  wins=sum(r>1 for r in ratios),stock_raw=av,blood_raw=bv)
        results.append(dict(workload=kind,streams=n,trials=len(pairs),requests=len(pairs_outputs),
                            total_generated=sum(b["server_tokens"] for _,b in pairs),
                            digest_mismatches=mismatches,cached_prompt_tokens=cached,metrics=metrics))
    return results


def display(rows):
    print("workload C  matched outputs   wall tok/s      decode tok/s    first token ms    paired speedup (wins)")
    for row in rows:
        metrics = row["metrics"]
        k = "ttft_ms" if row["workload"].startswith(("prefill","ctx")) else "wall_tps"
        print(f"{row['workload']:8s} {row['streams']}  {row['requests']-row['digest_mismatches']:3d}/{row['requests']:<3d}      ",
              *(f"{metrics[f]['stock']:6.2f}/{metrics[f]['blood']:6.2f}" for f in ["wall_tps","decode_tps","ttft_ms"]),
              f"   {metrics[k]['median_ratio']:.4f}x ({metrics[k]['wins']}/{row['trials']})")
        if any(row["cached_prompt_tokens"]):
            print("Cached prompt tokens:",row["cached_prompt_tokens"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stock")
    parser.add_argument("flow")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    rows = compare(read(args.stock),read(args.flow))
    if args.out:
        args.out.write_text(json.dumps(rows,indent=2)+"\n")
    display(rows)
