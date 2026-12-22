"""Fresh, normal server builds. Leave prefix reuse enabled and check cache counters."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys

from engine import batch, exchange, idle, MIA, MODEL, STOCK


def answers(path,tok,output):
    from tekken_tokenizer import split_reasoning_and_tools
    qs = [("What is 37 plus 24? Reply with the number alone.","61"),
          ("Which country has Tokyo as its capital? Reply with just the country name.","Japan"),
          ("Return the reversed order of these ASCII letters as a single word: abcdef","fedcba"),
          ("What is the number of elements in the Python list [12, None, 50, 12]? Answer with one digit.","4")]
    with output.open("x") as f:
        for question,target in qs:
            idle(path)
            ids,_ = tok.encode_chat([dict(role="user",content=question)],reasoning_effort="low")
            req = dict(prompt_ids=ids,temperature=0,top_p=1,min_p=.005,max_tokens=256,
                       seed=771,stop_ids=[tok.eos_id])
            tokens = []
            for event in exchange(path,(json.dumps(req)+"\n").encode()):
                if "token" in event and event["token"] != tok.eos_id:
                    tokens.append(event["token"])
            if not event.get("done") or not tokens:
                raise ValueError("no completed answer")
            _,answer,_ = split_reasoning_and_tools(tok.decode_ids(tokens))
            safe = answer.strip().strip(".").strip()
            score = safe.casefold()==target.casefold()
            print(json.dumps(dict(question=question,target=target,correct=score,generated=len(tokens),
                                  final_sha=hashlib.sha256(safe.encode()).hexdigest())),file=f,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--socket",default=STOCK)
    p.add_argument("--checks",type=Path,required=True)
    p.add_argument("--trials",type=int,default=5)
    args = p.parse_args()
    print(json.dumps(dict(health=idle(args.socket))),flush=True)
    sys.path.insert(0,str(MIA/"server"))
    from tekken_tokenizer import TekkenTokenizer
    with contextlib.redirect_stdout(sys.stderr):
        tok = TekkenTokenizer(str(MODEL))
    if not tok._mc_tok:
        raise RuntimeError("official tokenizer required")
    for n in (1,4,8):
        batch(args.socket,tok,n,640,48,"warmup",0)
    cases = [("prose",1,160,0),("code",4,160,0),("prose",8,160,0),
             ("sampled",8,160,1),("ctx512",1,16,0)]
    for i in range(args.trials):
        for j,(kind,n,count,temp) in enumerate(cases[i%5:]+cases[:i%5]):
            # Keep sampled and greedy prompts distinct and disjoint from the tuning sets.
            trial=700+i+(100 if kind=="sampled" else 0)
            batch(args.socket,tok,n,trial,count,kind,temp)
    answers(args.socket,tok,args.checks)


if __name__=="__main__":
    main()
