import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"


def check(path, expected):
    if not path.is_file():
        raise SystemExit(f"Missing file: {path.relative_to(ROOT)}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch: {path.relative_to(ROOT)}")


def manifest(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        check(ROOT / name, digest)
    print(f"Checked {len(lines)} files in {path.name}", flush=True)


def trace_check():
    with (ROOT / "metadata/traces.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len({r["path"] for r in rows}) != 1871 or len(rows) != 1871:
        raise SystemExit("Incorrect trace inventory")
    for row in rows:
        check(ROOT / row["path"], row["sha256"])
    print(f"Checked all {len(rows)} trace hashes", flush=True)


def compare(output, *command):
    result = subprocess.run([sys.executable, "-B", *command], cwd=CODE,
                            check=True, stdout=subprocess.PIPE)
    if result.stdout != (CODE / "results" / output).read_bytes():
        raise SystemExit(f"Output differs from results/{output}")
    print(f"Matched {output} using {' '.join(command)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Check Comity R32 without Jetson hardware.")
    parser.add_argument("--full", action="store_true", help="Also check the historical trace archive and R30 audit")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error("Use Python 3.11 or later.")
    data = ROOT / "metadata/data.sha256"
    if not data.is_file():
        parser.error("Extract Comity-R32-data.zip in the directory containing verify.py.")
    if args.full and not (CODE / "traces_r30_admit").is_dir():
        parser.error("Extract Comity-R32-traces.zip in the directory containing verify.py.")
    manifest(ROOT / "source.sha256")
    manifest(data)
    subprocess.run([sys.executable, "-B", "-m", "unittest", "test_r31", "test_r32"],
                   cwd=CODE, check=True)
    compare("r32_choices.json", "r32_select.py")
    compare("r32_sensitivity.json", "r32_sensitivity.py")
    compare("r32_audit.json", "audit_r32.py")
    if args.full:
        trace_check()
        compare("r31_audit.json", "audit_r30.py")
        compare("r32_sensitivity.json", "r32_sensitivity.py", "--raw")
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
