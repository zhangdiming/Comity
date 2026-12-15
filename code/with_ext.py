import runpy, sys
import edgert

EXT = {"yolov8s": dict(task="det", size=640), "yolo11s": dict(task="det", size=640)}

if __name__ == "__main__":
    edgert.MODELS.update(EXT)
    script = sys.argv[1]; sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
