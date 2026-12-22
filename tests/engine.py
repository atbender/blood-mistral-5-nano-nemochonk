"""Benchmark identical synthetic conversations against the raw engine socket.

Bypass HTTP/tokenizer overhead in timings. No live user prompts are read or logged.
Includes token stream digests, server counters and wall times for each request.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time

MIA = Path(os.environ.get("MIA", Path.home()/"recipes/mia-nano"))
MODEL = Path(os.environ.get("MODEL", Path.home()/"recipes/spark.cu/models/NemoChonk-Nano-95B-A7B-Preview"))
STOCK = f"/run/user/{os.getuid()}/mia-nano.sock"
TOPICS = "railways sailing printing music gardening aviation photography cities astronomy".split()


def exchange(path, req):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(360)
        sock.connect(path)
        sock.sendall(req)
        with sock.makefile("rb") as src:
            for line in src:
                ev = json.loads(line)
                if "error" in ev:
                    raise RuntimeError(ev["error"])
                yield ev
                if ev.get("done") or req == b'{"health":true}\n':
                    return
        raise RuntimeError("incomplete reply")


def health(path):
    return next(exchange(path, b'{"health":true}\n'))


def idle(path):
    h = health(path)
    if h.get("active_sessions") != 0 or h.get("pending_requests") != 0:
        raise RuntimeError("Engine busy, aborting before next batch")
    if h["max_slots"] != 8 or h["max_seq_len"] != 524288:
        raise RuntimeError("Wrong model configuration")
    return h


def inputs(tok, n, trial, limit, kind):
    for i in range(n):
        seed = 13000 + 100*trial + n*10 + i
        topic = TOPICS[(i+2*trial)%len(TOPICS)]
        if kind == "code":
            prompt = f"Task {seed}. Write Python code with tests for a streaming CSV processor for {topic} data, supporting quoted newlines, incremental aggregation and stable sorting."
        elif kind == "brief":
            prompt = f"Project {seed}. Give a numbered list of 30 distinctive ideas for a documentary about {topic}, including one concrete detail per item."
        elif kind == "prefill" or kind.startswith("ctx"):
            prompt = f"Document {seed}. Summarize this text. " + "".join(f"Item {j} discusses {TOPICS[j%9]} in {1991+j%31}. " for j in range(800))
        else:
            prompt = f"Essay {seed}. Write a vivid 1200-word essay about the history of {topic} and how it changed ordinary lives. Use continuous prose."
        ids, _ = tok.encode_chat([dict(role="user", content=prompt)], reasoning_effort="high")
        if kind == "prefill" or kind.startswith("ctx"):
            length = 4096 if kind=="prefill" else int(kind[3:])
            assert 32 <= length <= len(ids)
            ids = ids[:length-6] + ids[-6:]
            assert len(ids) == length
        obj = dict(prompt_ids=ids, temperature=1.0, top_p=1.0, min_p=0.005, seed=seed, max_tokens=limit, stop_ids=[tok.eos_id])
        yield (json.dumps(obj)+"\n").encode()


def batch(path, tok, n, trial, limit, kind, temperature=1.0):
    barrier = threading.Barrier(n, timeout=30)
    reqs = list(inputs(tok, n, trial, limit, kind))
    if temperature != 1.0:
        reqs = [(json.dumps(dict(json.loads(x), temperature=temperature))+"\n").encode() for x in reqs]
    def one(req):
        tokens = []
        first = None
        barrier.wait()
        start = time.monotonic()
        for event in exchange(path, req):
            if "token" in event:
                if first is None:
                    first = time.monotonic()
                tokens.append(event["token"])
            elif event.get("done"):
                end = time.monotonic()
                if first is None or len(tokens) != limit or event["generated_tokens"] != limit:
                    raise RuntimeError(f"incorrect length {len(tokens)} for {limit}: {event}")
                return dict(start=start, first=first, end=end, input_sha=hashlib.sha256(req).hexdigest(),
                            output_sha=hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest(),
                            ttft_ms=1000*(first-start), **event)
        raise AssertionError("no done")
    h = idle(path)
    with ThreadPoolExecutor(max_workers=n) as pool:
        rows = list(pool.map(one, reqs))
    stop = max(row["end"] for row in rows)
    wall = stop - min(row["start"] for row in rows)
    decode = stop - min(row["first"] for row in rows)
    delta = health(path)["generation_tokens_total"] - h["generation_tokens_total"]
    if delta != n*limit:
        raise RuntimeError(f"other traffic or inaccurate counters: {delta} != {n*limit}")
    print(json.dumps(dict(kind=kind, streams=n, trial=trial, tokens=limit,
                          wall_tps=n*limit/wall, decode_tps=n*(limit-1)/decode,
                          server_tokens=delta, requests=rows)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", default=STOCK)
    parser.add_argument("--idle", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    meta = idle(args.socket)
    print(json.dumps(dict(health=meta)), flush=True)
    if args.idle:
        return
    sys.path.insert(0, str(MIA/"server"))
    from tekken_tokenizer import TekkenTokenizer
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        tok = TekkenTokenizer(str(MODEL))
    if not tok._mc_tok:
        raise RuntimeError("reference Tekken tokenizer required")
    for n in ([1] if args.quick else [1, 2, 4, 8]):
        batch(args.socket, tok, n, 0, 64, "warmup")
    for r in range(1, args.trials+1):
        order = ((1,2,4,8),(8,4,2,1),(2,8,1,4),(4,1,8,2))[r%4]
        for n in ([1] if args.quick else order):
            batch(args.socket, tok, n, r, 256, "prose")
        batch(args.socket, tok, 1, 100+r, 256, "code")
        batch(args.socket, tok, 1, 200+r, 16, "prefill")


if __name__ == "__main__":
    main()
