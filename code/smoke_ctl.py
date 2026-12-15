import json, sys
import controllers as C
from scenario import charac, profile_from, saturation
from run import run, summarize

class A: pass
a = A(); a.model = "yolo11n"; a.slo = None; a.ctl_period = 0.25; a.max_workers = 5; a.max_depth = 6
a.gpu_stressor = "yolov8n_fp32"; a.runtime = "pipeline"
rows, cells = charac("yolo11n"); sat = saturation(rows); prof = profile_from(rows, sat)
print("sat", sat, "profile", json.dumps(prof))
if len(sys.argv) > 1 and sys.argv[1] == "learned":
    import learned; ctl = learned.LearnedController("yolo11n"); ctl.n_probe = 0
else:
    ctl = C.EdgeAdaRT(prof)
tr = run(a, [dict(dur=12, rate=0.6 * sat), dict(dur=12, rate=0.6 * sat, gpu=1), dict(dur=12, rate=0.35 * sat, cpu=4)], ctl, f"traces/smoke_ctl_{ctl.name}.json.gz")
for s in summarize(tr): print(s)
print("switches", tr["switches"], "probes", ctl.n_probe, "mask", tr["mask_counts"])
for e in ctl.log[:40]: print(e)
