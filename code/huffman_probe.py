import glob, os, time, statistics as st
from nvidia import nvimgcodec
files = sorted(glob.glob("data/frames/*.jpg"))[:60]
datas = [open(f, "rb").read() for f in files]
H = nvimgcodec.BackendKind.HYBRID_CPU_GPU
cfgs = {"default options (edgert.py)": dict(backends=[nvimgcodec.Backend(H)]),
        "hybrid_huffman_threshold=1e9 (CPU Huffman)": dict(backends=[nvimgcodec.Backend(H)], options="nvjpeg_cuda_decoder:hybrid_huffman_threshold=1000000000"),
        "hybrid_huffman_threshold=0 (GPU Huffman)": dict(backends=[nvimgcodec.Backend(H)], options="nvjpeg_cuda_decoder:hybrid_huffman_threshold=0")}
lines = [f"{len(datas)} frames of data/frames; per decode, decode + copy to host; medians"]
for name, kw in cfgs.items():
    dec = nvimgcodec.Decoder(**kw)
    for d in datas[:5]: dec.decode(d).cpu()
    cpu, wall, px = [], [], []
    for d in datas:
        c0, w0 = time.process_time(), time.perf_counter()
        im = dec.decode(d); _ = im.cpu()
        cpu.append((time.process_time() - c0) * 1e3); wall.append((time.perf_counter() - w0) * 1e3); px.append(im.shape[0] * im.shape[1])
    lines.append(f"{name:45s} cpu_ms {st.median(cpu):6.2f}  wall_ms {st.median(wall):6.2f}  frames above 1e6 px {sum(p > 1e6 for p in px)}/{len(px)}")
os.makedirs("results", exist_ok=True)
open("results/huffman_probe.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
