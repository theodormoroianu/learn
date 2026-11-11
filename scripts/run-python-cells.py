"""Run every extracted Python snippet with the local interpreter and report failures.

Usage: python scripts/run-python-cells.py python-cells.json [substring-filter]
A quiz snippet passes only if it prints the harness' success marker.
"""
import json
import subprocess
import sys

cells = json.load(open(sys.argv[1]))
only = sys.argv[2] if len(sys.argv) > 2 else ""
failures = 0
ran = 0
for c in cells:
    if only and only not in c["id"]:
        continue
    ran += 1
    try:
        r = subprocess.run([sys.executable, "-c", c["code"]], capture_output=True, text=True, timeout=180)
        ok = r.returncode == 0 and (c["kind"] != "quiz" or "all tests passed" in r.stdout)
        err = r.stderr[-2000:]
    except subprocess.TimeoutExpired:
        ok, err = False, "timeout"
    if not ok:
        failures += 1
        print(f"::error title=Python snippet failed::{c['id']}")
        print(err)
        print("-" * 70)
    else:
        print(f"ok   {c['id']}")
print(f"\n{ran} snippets, {failures} failures")
sys.exit(1 if failures else 0)
