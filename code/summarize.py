"""Outcome table per (asset, kappa, method) from results/*.jsonl.

usage: python summarize.py file1.jsonl[:tag] [file2.jsonl[:tag] ...]
A tag is appended to the method name of that file's non-vanilla runs.
"""
import collections
import json
import sys

import numpy as np
from math import comb


def fisher_greater(a, n1, b, n2):
    """One-sided Fisher exact p: P(X >= a), X ~ hypergeom(n1 + n2, a + b, n1)."""
    k, N = a + b, n1 + n2
    return sum(comb(k, x) * comb(N - k, n1 - x)
               for x in range(a, min(k, n1) + 1)) / comb(N, n1)


def method(r):
    kw = r["kw"]
    if r["policy"] == "random":
        return "vanilla"
    name = r["policy"] + (" b=%g" % kw["beta"] if "beta" in kw else "")
    if kw.get("t_cond") is False:
        name += " t-ignored"
    return name


def main(paths):
    g = collections.defaultdict(list)
    for p in paths:
        p, _, tag = p.partition(":")
        for l in open(p):
            r = json.loads(l)
            key = (r["teacher"].get("asset", "head"), r["teacher"]["kappa"])
            m = method(r)
            if tag and m != "vanilla":
                m += " [" + tag + "]"
            g[key + (m,)].append(r)
    for key in sorted(g):
        rs = g[key]
        c = collections.Counter(r["outcome"] for r in rs)
        n = len(rs)
        line = "%-6s k=%.1f %-24s n=%2d  " % (key[0], key[1], key[2], n)
        line += " ".join("%s=%d" % (o[:4], c[o]) for o in
                         ("success", "janus", "misplaced", "faceless",
                          "distorted"))
        line += "  psnr=%.1f" % np.mean([r["view_psnr"] for r in rs])
        base = g.get(key[:2] + ("vanilla",))
        if base and key[2] != "vanilla":
            s1 = sum(r["outcome"] == "success" for r in rs)
            s0 = sum(r["outcome"] == "success" for r in base)
            p = fisher_greater(s1, n, s0, len(base))
            line += "  p(success>vanilla)=%.3f" % p
        print(line)


if __name__ == "__main__":
    main(sys.argv[1:])
