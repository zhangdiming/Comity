import glob, time, threading, numpy as np, cv2
cv2.setNumThreads(1)
fs = sorted(glob.glob("data/frames/*.jpg"))[:40]; B = [np.fromfile(f, np.uint8) for f in fs]
print("mean KB", np.mean([len(b) for b in B]) / 1024)
t = time.perf_counter()
for b in B: cv2.imdecode(b, 1)
print("cv2 1 thread %.1f ms" % ((time.perf_counter() - t) / len(B) * 1e3))
for nt in [2, 4, 6]:
    def w():
        for b in B: cv2.imdecode(b, 1)
    th = [threading.Thread(target=w) for _ in range(nt)]; t = time.perf_counter()
    [x.start() for x in th]; [x.join() for x in th]
    print(f"cv2 {nt} threads: %.1f img/s" % (nt * len(B) / (time.perf_counter() - t)))
from nvidia import nvimgcodec as n
d = n.Decoder(backends=[n.Backend(n.BackendKind.HYBRID_CPU_GPU)]); d.decode(B[0].tobytes())
t = time.perf_counter()
for b in B: im = d.decode(b.tobytes())
import cupy as cp; cp.cuda.Device().synchronize()
print("nvjpeg hybrid %.1f ms" % ((time.perf_counter() - t) / len(B) * 1e3))
