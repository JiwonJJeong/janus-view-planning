"""Turn colab/dreamfusion_planner.ipynb into a batch script for a cluster GPU
(cluster/corgi_gpu.py): drops the pip cell, saves plots and GIFs to
results/corgi/ instead of displaying them."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(HERE, "..", "colab", "dreamfusion_planner.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
cells = ["\n".join(l for l in c.splitlines() if not l.lstrip().startswith("!")) for c in cells]
src = "\n\n".join(cells)
src = src.replace("plt.tight_layout(); plt.show()",
                  'plt.tight_layout(); plt.savefig(f"{OUT}/curves.png", dpi=150)')
src = src.replace('f"turntable_s{seed}.gif"', 'f"{OUT}/turntable_s{seed}.gif"')
src = src.replace("disp.display(disp.Image(filename=path))", "print('saved', path)")
src = src.replace("import imageio, IPython.display as disp", "import imageio")
src = src.replace("SEEDS     = [0]", "SEEDS     = [int(x) for x in os.environ.get(\"DF_SEEDS\", \"0\").split(\",\")]")
head = '''"""Generated from colab/dreamfusion_planner.ipynb by cluster/nb_to_script.py."""
import os, json, matplotlib
matplotlib.use("Agg")
OUT = os.environ.get("DF_OUT", "results/corgi")
os.makedirs(OUT, exist_ok=True)
'''
tail = '''

# summary for the report
summ = {f"{p}_s{s}": dict(label=r["label"], p_front_back=float(r["p_front"][np.abs(AZ) >= 150].mean()),
                          p_front=[float(v) for v in r["p_front"]],
                          k=[int(v) for v in r["hist"]["k"]], t=[float(v) for v in r["hist"]["t"]],
                          y=[float(v) for v in r["hist"]["y"]])
        for (p, s), r in results.items()}
json.dump(summ, open(f"{OUT}/summary.json", "w"))
for (p, s), r in results.items():
    torch.save(r["model"].state_dict(), f"{OUT}/{p}_s{s}.pt")
print("DONE", {k: v["label"] for k, v in summ.items()})
'''
open(os.path.join(HERE, "corgi_gpu.py"), "w").write(head + src + tail)
print("wrote cluster/corgi_gpu.py")
