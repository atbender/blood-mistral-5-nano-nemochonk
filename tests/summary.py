"""Audit CUDA graph timing samples and summarize median paired latency ratios."""
import json
import math
import sys
from statistics import median


def summarize(paths):
    checks = 0
    timed = 0
    for path in paths:
        with open(path) as src:
            for line in src:
                rec = json.loads(line)
                if "mismatches" in rec:
                    if rec["mismatches"] or not rec["elements"]:
                        raise ValueError(f"failed validation {path}: {rec}")
                    checks += 1
                if "pairs_us" not in rec:
                    continue
                pairs = rec["pairs_us"]
                ratios = [a/b for a,b in pairs]
                times = [median(t) for t in zip(*pairs)]
                for field,value in zip(["mia_us","blood_us","speedup"],[*times,median(ratios)]):
                    if not math.isclose(rec[field],value,rel_tol=1.e-6):
                        raise ValueError(f"invalid {field} for {rec['case']}")
                if rec["wins"] != sum(q > 1 for q in ratios):
                    raise ValueError(f"invalid win count for {rec['case']}")
                print(f"{rec['case']:40} {times[0]:9.3f} {times[1]:9.3f} us  {median(ratios):6.3f}x {rec['wins']:2d}/{len(pairs)}")
                timed += 1
    if checks == 0 or timed == 0:
        raise ValueError("no samples")
    print(f"{checks} correctness comparisons passed, {timed} paired timing cases")


if __name__ == "__main__":
    summarize(sys.argv[1:])
