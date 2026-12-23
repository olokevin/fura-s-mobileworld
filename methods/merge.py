"""Drive workers/merge_worker.py on one or more ES servers (launch/start_es_server.sh with WORKER=merge_worker.WorkerExtension).

  merge.py --servers URLS --history A.jsonl --history B.jsonl ... init          pes_init + replay every run
  merge.py --servers URLS ... apply --method ta --opts '{"lam": [1,1,1,1]}'      reset to base, then merge
  merge.py --servers URLS ... analyze --out stats.json                         Gram + spectral share (server 0)
  merge.py --servers URLS reset

Runs are ES histories (--history, replayed) or BP checkpoints (--ckpt, methods/bp.py c_s<step>.pt), in the order given.
Methods: ta, ties, iso_dense (on the server, mwt.merge_tensor) and seed_ties / seed_drop (shared-seed ES runs only).
--method iso_c is ta with lam = mwt.merge.unit_retention(Gram) from an analyze output (--gram).
The merged weights stay loaded, so eval.py without --history evaluates the merged model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'workers')]
from mwt.es_client import EsServer, load_gens  # noqa: E402
from mwt.merge import seed_drop, seed_ties, unit_retention  # noqa: E402


def call(url: str, method: str, *args):
    return EsServer(url, timeout=3600).call(method, *args)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--servers", required=True)
    p.add_argument("--history", action="append", default=[])
    p.add_argument("--ckpt", action="append", default=[], help="BP checkpoints (c_s<step>.pt) instead of --history")
    p.add_argument("--chunk", type=int, default=16, help="weights per apply/analyze call")
    p.add_argument("cmd", choices=["init", "apply", "analyze", "reset"])
    p.add_argument("--method", default="ta")
    p.add_argument("--opts", default="{}")
    p.add_argument("--out", default=None)
    p.add_argument("--lo", type=int, default=0, help="apply: first weight (diagnostics on a slice)")
    p.add_argument("--hi", type=int, default=0, help="apply: stop after this weight (0 = all)")
    p.add_argument("--gram", default=None, help="iso_c: analyze output with the runs' Gram matrix")
    p.add_argument("--cmax", type=float, default=1.5, help="iso_c: upper clip of the coefficients")
    a = p.parse_args()
    urls = a.servers.split(",")
    t0 = time.time()
    if a.cmd == "init":
        runs = []
        for h in a.history:
            gens = load_gens(h)
            runs.append([[s for r in gens for s in r["seeds"]], [c for r in gens for c in r["coeffs"]]])
        for u in urls:
            info = EsServer(u, timeout=3600).init()
            res = call(u, "pes_merge_load", a.ckpt) if a.ckpt else call(u, "pes_merge_prepare", runs)
            print(u, info["weights"], info["dim"], res, flush=True)
    elif a.cmd == "reset":
        for u in urls:
            call(u, "pes_merge_reset")
    elif a.cmd == "apply" and a.method.startswith("seed_"):
        # Runs that share their seed sequence are vectors of per-seed coefficients; merge those and replay.
        opts = json.loads(a.opts)
        seeds, mat = None, []
        for h in a.history:
            gens = load_gens(h)
            sd = [s for r in gens for s in r["seeds"]]
            assert seeds is None or sd == seeds, "runs do not share seeds"
            seeds = sd
            mat.append([c for r in gens for c in r["coeffs"]])
        cols = list(zip(*mat))
        if a.method == "seed_ties":
            co = seed_ties(cols, opts.get("lam", 1.0), opts.get("mean", True))
        elif a.method == "seed_drop":
            co = seed_drop(cols)
        else:
            raise ValueError(a.method)
        for u in urls:
            call(u, "pes_merge_reset")
            call(u, "pes_update", seeds, co)
        print(a.method, opts, "nonzero", sum(1 for c in co if c), "norm", sum(c * c for c in co) ** 0.5, flush=True)
        if a.out:
            json.dump({"method": a.method, "opts": opts, "seeds": seeds, "coeffs": co}, open(a.out, "w"))
    elif a.cmd == "apply":
        opts = json.loads(a.opts)
        if a.method == "iso_c":  # task arithmetic with the unit-retention coefficients of the runs' Gram matrix
            assert a.gram, "--method iso_c needs --gram (an analyze output)"
            gram = json.load(open(a.gram))["gram"]
            opts = {"lam": [round(x, 4) for x in unit_retention(gram, a.cmax)]}
            a.method = "ta"
            print("iso_c lam", opts["lam"], flush=True)
        res = []
        for u in urls:
            call(u, "pes_merge_reset")
            out = {"coef": [], "dw2": []}
            lo = a.lo
            while True:
                r = call(u, "pes_merge_apply", a.method, opts, lo, lo + a.chunk)
                out["coef"] += r["coef"]
                out["dw2"] += r["dw2"]
                for k in ("err2", "ta2"):
                    out.setdefault(k, []).extend(r.get(k, []))
                lo += a.chunk
                if r["n"] < a.chunk or (a.hi and lo >= a.hi):
                    break
            res.append(out)
            print(u, a.method, opts, f"{time.time() - t0:.0f}s", flush=True)
        if a.out:
            json.dump({"method": a.method, "opts": opts, "server0": res[0]}, open(a.out, "w"))
    elif a.cmd == "analyze":
        tot = None
        nw = int(call(urls[0], "pes_merge_count"))
        for lo in range(0, nw, a.chunk):
            r = call(urls[0], "pes_merge_analyze", lo, lo + a.chunk)
            if tot is None:
                tot = r
            else:
                tot["gram"] = [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(tot["gram"], r["gram"])]
                tot["fro2"] = [x + y for x, y in zip(tot["fro2"], r["fro2"])]
                tot["spec2"] = [x + y for x, y in zip(tot["spec2"], r["spec2"])]
        print(json.dumps(tot), flush=True)
        if a.out:
            json.dump(tot, open(a.out, "w"), indent=1)
    print(f"{a.cmd} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
