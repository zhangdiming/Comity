import gc, json, os, queue, threading, time
from dataclasses import dataclass, asdict
import numpy as np, cv2, cupy as cp, cupyx, tensorrt as trt

cv2.setNumThreads(1)
LOG = trt.Logger(trt.Logger.ERROR)
MODELS = {
    "mobilenetv3_small": dict(task="cls", size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    "efficientnet_lite0": dict(task="cls", size=224, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    "yolov8n": dict(task="det", size=640),
    "yolo11n": dict(task="det", size=640),

    "yolo11n_seg": dict(task="seg", size=640),
    "deit_tiny": dict(task="cls", size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
}
MAX_FRAME = 1920 * 1920 * 3
PLACEMENTS = ("cpu", "gpur", "gpud", "cpus")


SCALED = {2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


def jpeg_size(buf):

    b = buf.tobytes() if hasattr(buf, "tobytes") else bytes(buf); i = 2
    while i < len(b) - 9:
        if b[i] != 0xFF: i += 1; continue
        m = b[i + 1]
        if m in (0xC0, 0xC1, 0xC2): return (b[i + 5] << 8 | b[i + 6], b[i + 7] << 8 | b[i + 8])
        i += 2 + (b[i + 2] << 8 | b[i + 3])
    return None


def scale_factor(h, w, spec):

    f = 1
    for c in (2, 4, 8):
        if spec["task"] != "cls" and max(h, w) / c >= spec["size"] and min(h, w) / c >= spec["size"] * min(h, w) / max(h, w): f = c
    return f

try:
    from nvidia import nvimgcodec
    _NVJPEG = nvimgcodec.Decoder(backends=[nvimgcodec.Backend(nvimgcodec.BackendKind.HYBRID_CPU_GPU)]) is not None
except Exception:
    nvimgcodec, _NVJPEG = None, False


def spec_of(model):
    s = dict(MODELS[model]); s["name"] = model
    if s["task"] == "cls":
        s["mean"], s["std"] = np.array(s["mean"], np.float32), np.array(s["std"], np.float32)
    else:
        s["mean"], s["std"] = np.zeros(3, np.float32), np.ones(3, np.float32)
    return s


def geometry(h, w, spec):

    s = spec["size"]
    if spec["task"] == "cls":
        return s, s, 0, 0, None
    r = min(s / h, s / w); nh, nw = round(h * r), round(w * r)
    return nh, nw, (s - nh) // 2, (s - nw) // 2, r


def cpu_preprocess(img, spec, out):
    s = spec["size"]; h, w = img.shape[:2]; nh, nw, top, left, r = geometry(h, w, spec)
    if spec["task"] == "cls":
        x = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
    else:
        x = np.full((s, s, 3), 114, np.uint8)
        x[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = (x[:, :, ::-1].astype(np.float32) * (1 / 255.0) - spec["mean"]) / spec["std"]
    out[0] = x.transpose(2, 0, 1)
    return (r, left, top)


_KERNEL = cp.RawKernel(r'''
extern "C" __global__ void prep(const unsigned char* src, int H, int W, int pitch, int bgr,
                                float* dst, int S, int nh, int nw, int top, int left,
                                float m0, float m1, float m2, float s0, float s1, float s2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= S || y >= S) return;
    float v[3] = {114.f/255.f, 114.f/255.f, 114.f/255.f};
    int ix = x - left, iy = y - top;
    if (ix >= 0 && iy >= 0 && ix < nw && iy < nh) {
         
        float fx = (ix + 0.5f) * W / (float)nw - 0.5f, fy = (iy + 0.5f) * H / (float)nh - 0.5f;
        fx = fmaxf(fx, 0.f); fy = fmaxf(fy, 0.f);
        int x0 = min((int)fx, W - 1), y0 = min((int)fy, H - 1);
        int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
        float ax = fx - x0, ay = fy - y0;
        for (int c = 0; c < 3; ++c) {
            int sc = bgr ? 2 - c : c;    
            float p00 = src[y0 * pitch + x0 * 3 + sc], p01 = src[y0 * pitch + x1 * 3 + sc];
            float p10 = src[y1 * pitch + x0 * 3 + sc], p11 = src[y1 * pitch + x1 * 3 + sc];
            float t = (p00 * (1 - ax) + p01 * ax) * (1 - ay) + (p10 * (1 - ax) + p11 * ax) * ay;
            v[c] = rintf(t) / 255.f;     
        }
    }
    float m[3] = {m0, m1, m2}, sd[3] = {s0, s1, s2};
    for (int c = 0; c < 3; ++c) dst[(c * S + y) * S + x] = (v[c] - m[c]) / sd[c];
}
''', "prep")


def gpu_preprocess(src, H, W, pitch, bgr, spec, d_in, stream):
    s = spec["size"]; nh, nw, top, left, r = geometry(H, W, spec); m, sd = spec["mean"], spec["std"]
    with stream:
        _KERNEL(((s + 15) // 16, (s + 15) // 16), (16, 16),
                (src, np.int32(H), np.int32(W), np.int32(pitch), np.int32(bgr), d_in, np.int32(s),
                 np.int32(nh), np.int32(nw), np.int32(top), np.int32(left),
                 np.float32(m[0]), np.float32(m[1]), np.float32(m[2]),
                 np.float32(sd[0]), np.float32(sd[1]), np.float32(sd[2])))
    return (r, left, top)


def postprocess(y, spec, meta, conf=0.25, iou=0.45):
    if spec["task"] == "seg":
        return seg_postprocess(y, spec, meta, conf, iou)
    if spec["task"] == "cls":
        z = y.reshape(-1).astype(np.float64); p = np.exp(z - z.max()); p /= p.sum()
        top = np.argsort(-p)[:5]
        return {"top5": top.tolist(), "p": np.round(p[top], 4).tolist()}
    pred = y.reshape(y.shape[-2], y.shape[-1]).T
    scores = pred[:, 4:]; cls = scores.argmax(1); sc = scores[np.arange(len(cls)), cls]
    k = sc > conf; boxes, sc, cls = pred[k, :4], sc[k], cls[k]
    if len(sc) == 0:
        return {"boxes": [], "cls": [], "conf": []}
    r, left, top = meta
    xywh = boxes.copy(); xywh[:, 0] -= xywh[:, 2] / 2; xywh[:, 1] -= xywh[:, 3] / 2
    keep = np.array(cv2.dnn.NMSBoxesBatched(xywh.tolist(), sc.tolist(), cls.tolist(), conf, iou)).reshape(-1)
    b = xywh[keep]; b[:, 0] = (b[:, 0] - left) / r; b[:, 1] = (b[:, 1] - top) / r; b[:, 2:] /= r
    return {"boxes": np.round(b, 1).tolist(), "cls": cls[keep].tolist(), "conf": np.round(sc[keep], 3).tolist()}


def seg_postprocess(ys, spec, meta, conf, iou, nm=32):

    pred, protos = (ys[0], ys[1]) if ys[0].ndim == 3 else (ys[1], ys[0])
    pred = pred.reshape(pred.shape[-2], pred.shape[-1]).T
    nc = pred.shape[1] - 4 - nm
    scores = pred[:, 4:4 + nc]; cls = scores.argmax(1); sc = scores[np.arange(len(cls)), cls]
    k = sc > conf; boxes, sc, cls, coef = pred[k, :4], sc[k], cls[k], pred[k, 4 + nc:]
    if len(sc) == 0:
        return {"boxes": [], "cls": [], "conf": [], "area": []}
    xywh = boxes.copy(); xywh[:, 0] -= xywh[:, 2] / 2; xywh[:, 1] -= xywh[:, 3] / 2
    keep = np.array(cv2.dnn.NMSBoxesBatched(xywh.tolist(), sc.tolist(), cls.tolist(), conf, iou)).reshape(-1)
    pr = protos.reshape(nm, -1); ph, pw = protos.shape[-2:]
    m = 1 / (1 + np.exp(-(coef[keep] @ pr))).reshape(-1, ph, pw)
    s = spec["size"]; areas = []
    for i, j in enumerate(keep):
        x0, y0, w, h = (xywh[j] * ph / s).astype(int)
        mk = m[i, max(y0, 0):y0 + h + 1, max(x0, 0):x0 + w + 1] > 0.5
        areas.append(int(mk.sum()))
    r, left, top = meta
    b = xywh[keep]; b[:, 0] = (b[:, 0] - left) / r; b[:, 1] = (b[:, 1] - top) / r; b[:, 2:] /= r
    return {"boxes": np.round(b, 1).tolist(), "cls": cls[keep].tolist(), "conf": np.round(sc[keep], 3).tolist(), "area": areas}


class Engine:
    def __init__(self, path):
        self.engine = trt.Runtime(LOG).deserialize_cuda_engine(open(path, "rb").read())
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.outs = sorted(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.out = self.outs[0]
        self.in_shape = (1,) + tuple(self.engine.get_tensor_shape(self.inp))[1:]
        self.out_shapes = [(1,) + tuple(self.engine.get_tensor_shape(n))[1:] for n in self.outs]
        self.out_shape = self.out_shapes[0]
        self.device_memory = self.engine.device_memory_size_v2 if hasattr(self.engine, "device_memory_size_v2") \
            else self.engine.device_memory_size


class Slot:


    def __init__(self, eng, idx, use_graph=True):
        self.idx = idx; self.eng = eng; self.graph = None
        self.ctx = eng.engine.create_execution_context(); self.ctx.set_input_shape(eng.inp, eng.in_shape)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.done = cp.cuda.Event(block=True, disable_timing=True)
        self.d_in = cp.empty(eng.in_shape, cp.float32)
        self.d_outs = [cp.empty(s, cp.float32) for s in eng.out_shapes]
        self.h_in = cupyx.empty_pinned(eng.in_shape, np.float32)
        self.h_outs = [cupyx.empty_pinned(s, np.float32) for s in eng.out_shapes]
        self.d_out, self.h_out = self.d_outs[0], self.h_outs[0]
        self.h_frame = cupyx.empty_pinned((MAX_FRAME,), np.uint8)
        self.d_frame = cp.empty((MAX_FRAME,), cp.uint8)
        self.ctx.set_tensor_address(eng.inp, self.d_in.data.ptr)
        for n, d in zip(eng.outs, self.d_outs): self.ctx.set_tensor_address(n, d.data.ptr)
        self.keep = None
        if use_graph:

            self.ctx.execute_async_v3(self.stream.ptr); self.stream.synchronize()


            gc.collect(); gc.disable()
            try:
                self.stream.begin_capture(cp.cuda.runtime.streamCaptureModeThreadLocal)
                self._enqueue(); self.graph = self.stream.end_capture()
            finally:
                gc.enable()

    def h2d(self, dst, src, nbytes):
        cp.cuda.runtime.memcpyAsync(dst.data.ptr, src.ctypes.data, nbytes, cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)

    def _enqueue(self):

        self.ctx.execute_async_v3(self.stream.ptr)
        for h, d in zip(self.h_outs, self.d_outs):
            cp.cuda.runtime.memcpyAsync(h.ctypes.data, d.data.ptr, h.nbytes, cp.cuda.runtime.memcpyDeviceToHost, self.stream.ptr)

    def outputs(self):
        return [h.copy() for h in self.h_outs] if len(self.h_outs) > 1 else self.h_out.copy()

    def run_engine(self):
        if self.graph is not None: self.graph.launch(self.stream)
        else: self._enqueue()
        self.done.record(self.stream)


@dataclass
class Config:
    placement: str = "cpu"
    workers: int = 2
    depth: int = 3

    def key(self):
        return f"{self.placement}-w{self.workers}-d{self.depth}"


class Request:
    __slots__ = ("rid", "stream_id", "jpeg", "t_arrive", "deadline", "t", "result", "cfg", "dropped", "slot")

    def __init__(self, rid, stream_id, jpeg, t_arrive, deadline=None):
        self.rid, self.stream_id, self.jpeg, self.t_arrive, self.deadline = rid, stream_id, jpeg, t_arrive, deadline
        self.t = {}; self.result = None; self.cfg = None; self.dropped = False; self.slot = None


class Pipeline:


    def __init__(self, eng, spec, cfg=Config(), max_workers=5, max_depth=6, drop_late=True, use_graph=True):
        self.eng, self.spec, self.max_workers, self.max_depth = eng, spec, max_workers, max_depth
        self.slots = [Slot(eng, i, use_graph) for i in range(max_depth)]
        self.cv = threading.Condition(); self.free = list(self.slots); self.inflight = 0
        self.inq = queue.Queue(); self.postq = queue.Queue(); self.drop_late = drop_late
        self.on_done = None; self.cfg = cfg; self.switches = 0; self.masked = {}
        self.decoders = {}; self._stop = False; self.threads = []
        for i in range(max_workers): self._spawn(self._worker, i)
        for _ in range(2): self._spawn(self._post)


    def admissible(self, cfg):

        if cfg.placement not in PLACEMENTS: return False, "placement"
        if cfg.placement == "gpud" and not _NVJPEG: return False, "nvjpeg-unavailable"
        if cfg.placement == "cpus" and self.spec["task"] == "cls": return False, "scaled-decode-too-small"
        if not 1 <= cfg.workers <= self.max_workers: return False, "workers"
        if not 1 <= cfg.depth <= self.max_depth: return False, "depth"
        return True, ""

    def set_config(self, cfg):
        ok, why = self.admissible(cfg)
        if not ok:
            self.masked[why] = self.masked.get(why, 0) + 1; return False
        with self.cv:
            if cfg != self.cfg: self.switches += 1
            self.cfg = cfg; self.cv.notify_all()
        return True

    def queue_len(self):
        return self.inq.qsize()


    def _spawn(self, f, *a):
        th = threading.Thread(target=f, args=a, daemon=True); th.start(); self.threads.append(th)

    def submit(self, req):
        self.inq.put(req)

    def _acquire(self, wid):

        with self.cv:

            while not self._stop and (self.inflight >= self.cfg.depth or not self.free):
                self.cv.wait(0.05)
            if self._stop: return None, None
            self.inflight += 1
            return self.free.pop(), self.cfg

    def _release(self, slot):
        with self.cv:
            self.inflight -= 1; self.free.append(slot); self.cv.notify_all()

    def _worker(self, wid):
        while True:
            with self.cv:
                while not self._stop and wid >= self.cfg.workers: self.cv.wait(0.05)
            if self._stop: return
            try:
                req = self.inq.get(timeout=0.05)
            except queue.Empty:
                continue
            req.t["deq"] = time.perf_counter()
            if self.drop_late and req.deadline is not None and req.t["deq"] > req.deadline:
                req.dropped = True; req.t["end"] = req.t["deq"]
                if self.on_done: self.on_done(req)
                continue
            slot, cfg = self._acquire(wid)
            if slot is None: return
            req.cfg = cfg; req.slot = slot.idx; req.t["start"] = time.perf_counter()
            meta = self._prepare(req, slot, cfg.placement); req.t["pre"] = time.perf_counter()
            slot.run_engine(); req.t["launch"] = time.perf_counter()
            self.postq.put((req, slot, meta))

    def _decoder(self):
        tid = threading.get_ident()
        if tid not in self.decoders:
            self.decoders[tid] = nvimgcodec.Decoder(backends=[nvimgcodec.Backend(nvimgcodec.BackendKind.HYBRID_CPU_GPU)])
        return self.decoders[tid]

    def _prepare(self, req, slot, placement):
        spec, eng = self.spec, self.eng
        if placement == "cpu":
            img = cv2.imdecode(req.jpeg, cv2.IMREAD_COLOR); req.t["dec"] = time.perf_counter()
            meta = cpu_preprocess(img, spec, slot.h_in)
            slot.h2d(slot.d_in, slot.h_in, slot.h_in.nbytes)
            return meta
        if placement == "cpus":
            hw = jpeg_size(req.jpeg); f = scale_factor(*hw, spec) if hw else 1
            img = cv2.imdecode(req.jpeg, SCALED[f] if f > 1 else cv2.IMREAD_COLOR); req.t["dec"] = time.perf_counter()
            r, left, top = cpu_preprocess(img, spec, slot.h_in)
            slot.h2d(slot.d_in, slot.h_in, slot.h_in.nbytes)
            return (r / f if r else r, left, top)
        if placement == "gpur":
            img = cv2.imdecode(req.jpeg, cv2.IMREAD_COLOR); req.t["dec"] = time.perf_counter()
            H, W = img.shape[:2]; n = H * W * 3
            np.copyto(slot.h_frame[:n].reshape(H, W, 3), img)
            slot.h2d(slot.d_frame, slot.h_frame, n)
            return gpu_preprocess(slot.d_frame, H, W, W * 3, 1, spec, slot.d_in, slot.stream)

        im = self._decoder().decode(req.jpeg.tobytes(), cuda_stream=slot.stream.ptr); req.t["dec"] = time.perf_counter()
        H, W = im.shape[:2]; src = cp.asarray(im); slot.keep = (im, src)
        return gpu_preprocess(src, H, W, src.strides[0], 0, spec, slot.d_in, slot.stream)

    def _post(self):
        while True:
            item = self.postq.get()
            if item is None: return
            req, slot, meta = item; slot.done.synchronize(); req.t["gpu"] = time.perf_counter()
            y = slot.outputs(); slot.keep = None; self._release(slot)
            req.result = json.dumps(postprocess(y, self.spec, meta)); req.t["end"] = time.perf_counter()
            if self.on_done: self.on_done(req)

    def stop(self):
        with self.cv:
            self._stop = True; self.cv.notify_all()
        for _ in range(2): self.postq.put(None)


        for th in self.threads: th.join(timeout=5)


class SyncRuntime:


    def __init__(self, eng, spec, prealloc):
        self.eng, self.spec, self.prealloc = eng, spec, prealloc
        self.slot = Slot(eng, 0, use_graph=False)

    def run(self, req):
        t = req.t; t["start"] = time.perf_counter(); s = self.slot
        img = cv2.imdecode(req.jpeg, cv2.IMREAD_COLOR); t["dec"] = time.perf_counter()
        if self.prealloc:
            meta = cpu_preprocess(img, self.spec, s.h_in); t["pre"] = time.perf_counter()
            s.d_in.set(s.h_in, stream=s.stream); s.stream.synchronize()
            s.ctx.execute_async_v3(s.stream.ptr); s.stream.synchronize(); t["gpu"] = time.perf_counter()
            for h, d in zip(s.h_outs, s.d_outs): d.get(stream=s.stream, out=h)
            s.stream.synchronize(); y = s.outputs()
        else:
            h_in = np.empty(self.eng.in_shape, np.float32); meta = cpu_preprocess(img, self.spec, h_in)
            t["pre"] = time.perf_counter()
            d_in = cp.asarray(h_in); d_outs = [cp.empty(sh, cp.float32) for sh in self.eng.out_shapes]
            s.ctx.set_tensor_address(self.eng.inp, d_in.data.ptr)
            for n, d in zip(self.eng.outs, d_outs): s.ctx.set_tensor_address(n, d.data.ptr)
            s.ctx.execute_async_v3(cp.cuda.Stream.null.ptr); cp.cuda.Device().synchronize(); t["gpu"] = time.perf_counter()
            ys = [cp.asnumpy(d) for d in d_outs]; y = ys if len(ys) > 1 else ys[0]; del d_in, d_outs
        t["launch"] = t["pre"]
        req.result = json.dumps(postprocess(y, self.spec, meta)); t["end"] = time.perf_counter()
