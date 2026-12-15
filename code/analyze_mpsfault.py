import json
import numpy as np

rows = [json.loads(l) for l in open("results/mpsfault_demo.jsonl") if l.strip()]
out, txt = {}, []


def rng(v):
    v = [x for x in v if x is not None]
    return [round(float(min(v)), 3), round(float(max(v)), 3)] if v else None


for arm in ("mps", "separate"):
    for tg in ("service", "third", "control"):
        R = [r for r in rows if r["arm"] == arm and r["target"] == tg]
        if not R: continue
        share = [r["nb_post"]["n"] / r["nb_post"]["n_expected"] if r.get("nb_post") else None for r in R]
        surv = [bool(r.get("nb_alive")) and s is not None and s >= 0.9 for r, s in zip(R, share)]
        o = dict(runs=len(R), errors=[r.get("error") for r in R if r.get("error")], survives=int(sum(surv)),
                 alive=int(sum(bool(r.get("nb_alive")) for r in R)), completed_share=rng(share),
                 gap_max_s=rng([r.get("nb_gap_max_s") for r in R]), gap_start_s=rng([r.get("nb_gap_start_s") for r in R]),
                 p99_alone=rng([(r.get("nb_alone") or {}).get("p99") for r in R]),
                 p99_pre=rng([(r.get("nb_pre") or {}).get("p99") for r in R]),
                 p99_post=rng([(r.get("nb_post") or {}).get("p99") for r in R]),
                 nb_exit=sorted({str(r.get("nb_rc")) for r in R}),
                 nb_error=sorted({(r.get("nb_err") or [""])[-1][-80:] for r in R if not r.get("nb_alive")}),
                 fault_error=sorted({(r.get("fault_error") or "none")[:60] for r in R}))
        if tg in ("third", "control"):
            o["svc_post_ok"] = int(sum(bool(r.get("svc_post_ok")) for r in R))
            o["svc_miss_pre"] = rng([(r.get("svc_pre") or {}).get("miss") for r in R])
            o["svc_miss_post"] = rng([(r.get("svc_post") or {}).get("miss") for r in R])
        exp = {"mps": {"service": ("E1", 0), "third": ("E1", 0), "control": ("E3", len(R))},
               "separate": {"service": ("E2", len(R)), "third": ("E2", len(R)), "control": ("E3", len(R))}}[arm][tg]
        o["expectation"] = f"{exp[0]}: survives in {exp[1]} of {len(R)}"
        o["as_expected"] = o["survives"] == exp[1] and (tg != "third" or arm != "separate" or o["svc_post_ok"] == len(R))
        out[f"{arm}/{tg}"] = o
        txt.append(f"{arm:8s} {tg:8s} " + " ".join(f"{k}={v}" for k, v in o.items()))
json.dump(out, open("results/mpsfault_summary.json", "w"), indent=1)
open("results/mpsfault_summary.txt", "w").write("\n".join(txt) + "\n")
print("\n".join(txt))
