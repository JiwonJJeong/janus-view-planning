"""Run one line of a task list (JSON lines: [teacher_kw, policy, kw, seed, iters])
and write its result to results/<batch>/task_<i>.json.

usage: python cluster/task.py <tasks.jsonl> <index>"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from experiments import job  # noqa: E402
import run_anchor  # noqa: E402

path, i = sys.argv[1], int(sys.argv[2])
batch = os.path.splitext(os.path.basename(path))[0]
tk, pol, kw, seed, iters = json.loads(open(path).read().splitlines()[i])
out = os.path.join(HERE, "..", "results", batch)
os.makedirs(out, exist_ok=True)
r = (run_anchor.job((tk, kw, seed, iters)) if pol == "anchor"
     else job((tk, pol, kw, seed, iters)))
with open(os.path.join(out, f"task_{i:04d}.json"), "w") as f:
    json.dump(r, f)
print(batch, i, r["teacher"].get("asset", "head"), pol, kw.get("info", "-"),
      kw.get("risk_model", "-"), seed, r["outcome"], round(r["view_psnr"], 2),
      r["seconds"], flush=True)
