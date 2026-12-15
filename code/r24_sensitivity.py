import json, os
import analyze_r24 as A

DROP = dict(model="yolo11n", cotenant="lat_d1", load=0.35, rep=0, arm="typed")
_load = A.load


def load(models, pats=("r24c1_cells_{}.jsonl", "r24c1_mps_{}.jsonl")):
    by = _load(models, pats); k = (DROP["model"], DROP["cotenant"], DROP["load"])
    if k in by and DROP["arm"] in by[k]:
        rs = by[k][DROP["arm"]]; keep = [r for r in rs if not (r.get("rep") == DROP["rep"] and not r.get("mps"))]
        assert len(keep) == len(rs) - 1, (len(rs), len(keep)); by[k][DROP["arm"]] = keep
    return by


if __name__ == "__main__":
    A.load = load
    s = A.c1()["hypotheses"]
    out = {k: {q: v[q] for q in ("n", "n_nonzero", "mean_diff", "median_diff", "p", "p_holm", "lower", "higher",
                                  "models_expected_sign", "boot95")} for k, v in s.items()}
    json.dump(dict(dropped=DROP, hypotheses=out), open(os.path.join(A.R, "r24_sensitivity.json"), "w"), indent=1)
    for k, v in out.items(): print(k, v)
