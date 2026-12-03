#!/usr/bin/env python3
# tools/replay_kl.py — teacher-forced replay quality check between engine configurations.
#
# Temperature 0 is not bit-reproducible on this engine (speculative MTP + pool fill batching),
# so token-for-token equality is the wrong gate. Instead: teacher-force a fixed text, probe
# positions with /completion {probables: true, n_probs: N, n_predict: 1..3} — the generated
# steps run the hosted decode path — and compare the next-token distributions between two
# runs: argmax agreement and mean top-N KL divergence. Upstream's acceptance level: argmax
# flips at noise level, KL ~0.02-0.08 between two one-card runs.
#
# Run:  replay_kl.py --port 8091 --key KEY --out run-a1.json
# Diff: replay_kl.py --compare run-a1.json run-a4.json
import argparse, json, math, random, urllib.request

WORDS = ("lighthouse keeper island stone tower light night storm sea fog rock supply boat "
         "oil wick lens rotation signal ship cliff gull wind rain dawn dusk log book lantern "
         "paraffin glass iron stairs door window horizon tide anchor rope sail mast harbor "
         "village market bread cheese tea fire wood coal winter summer spring autumn path road "
         "hill valley river lake bridge farm field hay barn horse cow dog cat hen goat fence").split()

def build_text(n_tokens):
    rnd = random.Random(20261202)
    out, n = [], 0
    while n < n_tokens:
        ln = rnd.randint(6, 12)
        out.append(" ".join(rnd.choice(WORDS) for _ in range(ln)).capitalize() + ".")
        n += ln + 2
    return "\n".join(out)

def ask(url, key, prompt, steps, n_probs):
    body = json.dumps({"prompt": prompt, "temperature": 0, "n_predict": steps,
                       "cache_prompt": False, "n_probs": n_probs}).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)

def distributions(resp, steps, n_probs):
    # this server: completion_probabilities[step].top_logprobs[{id, logprob}]; keyed by token id
    steps_lp = resp.get("completion_probabilities")
    if isinstance(steps_lp, list) and steps_lp:
        return [{str(e["id"]): math.exp(e["logprob"]) for e in st.get("top_logprobs", [])} for st in steps_lp[:steps]]
    content = resp.get("content")
    if not isinstance(content, list) or not content:
        return None
    dists = []
    for s in range(steps):
        block = content[s * n_probs:(s + 1) * n_probs]
        if len(block) < n_probs:
            break
        d = {}
        for e in block:
            tok = e.get("tok") if "tok" in e else e.get("token", "")
            d[tok] = float(e.get("prob", 0.0))
        dists.append(d)
    return dists

def run(port, key, stride, steps, n_probs, n_tokens, out):
    words = build_text(n_tokens).replace("\n", " ").split(" ")
    url = "http://127.0.0.1:%d/completion" % port
    res = []
    for pos in range(256, len(words) - steps - 2, stride):
        prompt = " ".join(words[:pos])
        resp = ask(url, key, prompt, steps, n_probs)
        dists = distributions(resp, steps, n_probs)
        if not dists:
            print("probe %d: no probables array; content shape: %s" % (
                pos, json.dumps(resp.get("content"))[:120]))
            break
        res.append({"pos": pos, "dists": dists})
    json.dump(res, open(out, "w"))
    print("replay: %d probes x %d steps -> %s" % (len(res), res[0]["dists"].__len__() if res else 0, out))

def kl(p, q):
    ids = set(p) | set(q)
    s = sum(p.values()) or 1.0
    t = sum(q.values()) or 1.0
    tot = 0.0
    for i in ids:
        a = p.get(i, 0.0) / s
        if a <= 0:
            continue
        b = max(q.get(i, 0.0) / t, 1e-9)
        tot += a * math.log(a / b)
    return tot

def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    by_a = {x["pos"]: x["dists"] for x in A}
    agree = tot = 0
    kls = []
    dlp = []
    for x in B:
        da = by_a.get(x["pos"])
        if not da:
            continue
        for i in range(min(len(da), len(x["dists"]))):
            tot += 1
            ka = max(da[i], key=da[i].get)
            kb = max(x["dists"][i], key=x["dists"][i].get)
            agree += 1 if ka == kb else 0
            kls.append(kl(da[i], x["dists"][i]))
            for k in set(da[i]) & set(x["dists"][i]):
                dlp.append(abs(math.log(max(da[i][k], 1e-30)) - math.log(max(x["dists"][i][k], 1e-30))))
    print("argmax agreement %d/%d = %.3f, mean KL %.4f, max KL %.4f, mean |dlogprob| %.4f (max %.4f, %d shared)" % (
        agree, tot, agree / max(tot, 1), sum(kls) / max(len(kls), 1), max(kls) if kls else 0.0,
        sum(dlp) / max(len(dlp), 1), max(dlp) if dlp else 0.0, len(dlp)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--key", default="")
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--nprobs", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(a.compare[0], a.compare[1])
    else:
        run(a.port, a.key, a.stride, a.steps, a.nprobs, a.tokens, a.out)
