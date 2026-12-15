import yieldrt6


class YieldPipeline8(yieldrt6.YieldPipeline6):
    def __init__(self, *a, **kw):
        self.nowait = False
        super().__init__(*a, **kw)
        self.stats.update(nw_predict=0, nw_react=0)

    def reset_stats(self):
        super().reset_stats()
        with self.glock: self.stats.update(nw_predict=0, nw_react=0)

    def _conflict(self, s, e):
        return None if self.nowait else super()._conflict(s, e)

    def gate(self, req, placement, mode):
        if self.nowait and mode in ("predict", "react"):
            with self.glock: self.stats["nw_" + mode] = self.stats.get("nw_" + mode, 0) + 1
            mode = "predict"
        return super().gate(req, placement, mode)
