import runpy, sys
import edgert
from with_ext import EXT

EXT2 = dict(EXT, yolov8n_seg=dict(task="seg", size=640))

if __name__ == "__main__":
    edgert.MODELS.update(EXT2)
    script = sys.argv[1]; sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
