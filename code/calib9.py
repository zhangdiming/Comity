import runpy, sys
import edgert, yield_cells
from with_ext2 import EXT2

if __name__ == "__main__":
    edgert.MODELS.update(EXT2)
    yield_cells.MODELS = yield_cells.MODELS + ("yolov8n_seg",)
    sys.argv = ["yield_calib7.py"] + sys.argv[1:]
    runpy.run_path("yield_calib7.py", run_name="__main__")
