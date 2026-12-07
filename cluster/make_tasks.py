"""Write a task list for the cluster.

usage: python cluster/make_tasks.py <batch> '<json config>'
config as for code/experiments.py: {"teachers": [...], "policies": [[policy, kw], ...],
"seeds": n, "seed0": 0, "iters": 1500}. Writes cluster/tasks/<batch>.jsonl."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
name, cfg = sys.argv[1], json.loads(sys.argv[2])
s0 = cfg.get("seed0", 0)
lines = [json.dumps([tk, p, kw, s, cfg.get("iters", 1500)])
         for tk in cfg["teachers"] for p, kw in cfg["policies"]
         for s in range(s0, s0 + cfg["seeds"])]
os.makedirs(os.path.join(HERE, "tasks"), exist_ok=True)
with open(os.path.join(HERE, "tasks", name + ".jsonl"), "w") as f:
    f.write("\n".join(lines) + "\n")
print(len(lines), "tasks ->", f"cluster/tasks/{name}.jsonl")
