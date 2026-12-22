"""Single-load interleaving. The two arms have distinct CUDA graph caches."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

from engine import batch, idle, MIA, MODEL


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--socket",required=True)
    p.add_argument("--trials",type=int,default=8)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--suite",choices=["original","expanded"],default="original")
    args = p.parse_args()
    assert args.trials > 0
    meta = idle(args.socket)
    sys.path.insert(0, str(MIA/"server"))
    from tekken_tokenizer import TekkenTokenizer
    with contextlib.redirect_stdout(sys.stderr):
        tok = TekkenTokenizer(str(MODEL))
    if not tok._mc_tok:
        raise RuntimeError("reference Tekken tokenizer required")
    selector = Path(os.environ["BF_TEST_MODE"])
    with contextlib.ExitStack() as stack:
        files = {arm:stack.enter_context((args.dest/f"{arm}.jsonl").open("x"))
                 for arm in ["A","B","A2"]}
        for f in files.values():
            print(json.dumps(dict(health=meta)),file=f,flush=True)
        def run(arm, kind, n, trial, count, temp=0.0):
            idle(args.socket)
            selector.write_text(arm[0])
            print(json.dumps([arm,kind,n,trial,count,temp]),flush=True)
            with contextlib.redirect_stdout(files[arm]):
                batch(args.socket,tok,n,trial,count,kind,temp)
            # Callback delivery can precede slot release.
            for _ in range(100):
                try:
                    idle(args.socket)
                    return
                except RuntimeError:
                    time.sleep(0.02)
            raise RuntimeError("engine did not drain")
        for n in [1,2,4,8]:
            for arm in ["A","B"]:
                run(arm,"warmup",n,0,48)
        # Pre-registered order. Change who goes first for each successive pair.
        # A2 repeats A for the single-stream cases to test reproducibility.
        cases = [("code",1,192),("prose",1,192),("prose",2,128),("prose",4,128),
                 ("prose",8,128),("sampled",1,160),("prefill",1,16)]
        if args.suite=="expanded":
            cases.extend([("brief",1,64),("ctx128",1,16),("ctx512",1,16),("ctx1024",1,16)])
        for r in range(1,args.trials+1):
            for j,(kind,n,count) in enumerate(cases):
                order = ["A","B"] if (r+j)%2 else ["B","A"]
                if n == 1:
                    order.append("A2")
                for arm in order:
                    run(arm,kind,n,r+300,count,1.0 if kind == "sampled" else 0.0)
    selector.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
