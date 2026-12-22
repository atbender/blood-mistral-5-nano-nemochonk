"""Full panel for unmodified executables. No A/B switches, prefix cache on."""
import argparse
import contextlib
import json
import sys

from engine import batch, idle, MIA, MODEL, STOCK


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--socket",default=STOCK)
    p.add_argument("--trials",type=int,default=8)
    args = p.parse_args()
    print(json.dumps(dict(health=idle(args.socket))),flush=True)
    sys.path.insert(0,str(MIA/"server"))
    from tekken_tokenizer import TekkenTokenizer
    with contextlib.redirect_stdout(sys.stderr):
        tok = TekkenTokenizer(str(MODEL))
    if not tok._mc_tok:
        raise RuntimeError("official tokenizer required")
    for n in (1,2,4,8):
        batch(args.socket,tok,n,999,48,"warmup",0)
    # Give each document length a different key, even when repeats
    # are admitted by the stock prefix cache.
    cases = [("code",1,192,0),("prose",1,192,0),("prose",2,128,0),("prose",4,128,0),
             ("prose",8,128,0),("sampled",1,160,100),("prefill",1,16,0),
             ("brief",1,64,0),("ctx128",1,16,200),("ctx512",1,16,300),
             ("ctx1024",1,16,400)]
    for i in range(args.trials):
        start = (3*i)%len(cases)
        for kind,n,count,offset in cases[start:]+cases[:start]:
            batch(args.socket,tok,n,1201+i+offset,count,kind,1.0 if kind=="sampled" else 0.0)


if __name__=="__main__":
    main()
