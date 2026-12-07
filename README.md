# Information-Driven View Selection against the Janus Effect in DreamGaussian

Text-to-3D methods such as DreamFusion and DreamGaussian train a 3D asset by
rendering it from random cameras and asking a frozen 2D diffusion model to
correct each render (score distillation, SDS). The diffusion model often
misreads a back view as a front view, and the asset grows a face on every side
(the *Janus effect*).

This project treats the camera as a sensor that the generator controls. Each SDS
call is modelled as a probabilistic measurement that sometimes reads the wrong
view. Two Bayes filters track the state:

- an **information filter** tracks how well each Gaussian of the asset is
  already known;
- an **anchored misread-risk filter** (an EKF on the logit of the misread
  probability) predicts how likely the teacher is to misread each camera. The
  prediction depends on how much known content that view shows, relative to
  the noise level.

The planner then **samples** each camera in proportion to its expected
correct information, `(1 − P_J) · EER`. Random cameras are the special case
where this score is constant.

![Teaser](figs/teaser.png)

*The rabbit with a mirrored second-front teacher. Random cameras (middle row)
collapse into a shape that shows the front from every side. The anchored
planner (bottom row) keeps a single face and a proper back.*

The full write-up is [`report.pdf`](report.pdf).

## Results at a glance

| Object | Random cameras: success | Anchored planner: success | One-sided Fisher p |
|---|---|---|---|
| Rabbit (mirrored teacher, w_J = −11) | 1 / 6 | 5 / 6 | 0.04 |
| Dragon (mirrored teacher, w_J = −11) | 3 / 6 | 2 / 6 | 0.88 |
| Head (colour-only Janus) | 3 / 18 | 3 / 18 | 0.67 |

- **Rabbit:** the gain holds at every second-front strength from −7 to −11.
- **Head:** a greedy render-based planner reaches 8/18. The report explains
  why the anchored planner does not help on the head: its error is in colour,
  not geometry.
- **Stable Diffusion 1.5:** a run with the real model as teacher is in
  Appendix B of the report.

## How it works

Running Stable Diffusion for every configuration is too expensive, so most
experiments use a **CPU surrogate** in which the Janus effect can be
controlled and measured:

| Part | File | What it is |
|---|---|---|
| Teacher | `code/teacher.py` | A view-biased 2D prior with a closed-form denoiser. It conditions only on the noisy image and a view word, and sometimes denoises toward the wrong view. |
| Student | `code/gs.py` | A basic 3D Gaussian Splatting model, trained by SDS. |
| Objects | `code/scene.py`, `code/assets.py` | A textured head, and the Stanford Bunny and Dragon meshes. |
| Asset filter, view classifier, earlier planners | `code/planner.py` | |
| Anchored misread-risk filter | `code/planner_anchor.py` | |
| Planning loop with the anchored planner | `code/run_anchor.py` | |
| Loop for random cameras and the greedy planners | `code/run.py` | |
| Outcome metrics | `code/metrics.py` | Face count, Janus / wrong shape, view PSNR. |

## Repository layout

```
report.tex, report.pdf     the report (IEEE style)
code/                      surrogate, planners, experiments, analysis and figure scripts
cluster/                   SLURM job-array runner and the task lists used for the report
colab/                     notebook: the anchored planner with Stable Diffusion 1.5 and CLIP
data/                      decimated Stanford Bunny and Dragon meshes (.npz)
results/                   raw runs (JSON lines) and the generated tables and numbers
figs/                      every figure in the report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=1        # one core per run; runs are parallelised across processes
```

## Reproducing the report

All runs used in the report are already in `results/*.jsonl`. To regenerate
every table, number and figure from them:

```bash
cd code
python analyze_final.py     # results/final_*.tex|json, results/appendix_*.tex, most figs/
python make_teaser.py       # figs/teaser.*
python make_diagram.py      # figs/system.png
python make_gpu_fig.py      # figs/app_gpu_*  (from results/corgi/)
cd .. && latexmk -pdf report.tex
```

### Running new experiments

To run on a laptop (anchored planner, rabbit, seeds 0–5, 4 processes):

```bash
cd code
python run_anchor.py my_batch bunny 0-5 '{}' 4     # appends to results/my_batch.jsonl
```

To run on a SLURM cluster, with one core per run:

```bash
python cluster/make_tasks.py <batch> '<json config>'   # writes cluster/tasks/<batch>.jsonl
bash cluster/submit.sh cluster/tasks/<batch>.jsonl     # on the login node
bash cluster/fetch.sh <batch>                          # on the laptop: merge into results/<batch>.jsonl
```

The task lists behind the reported mesh results are
`cluster/tasks/mirror*.jsonl`. They cover the second-front strength sweep,
both policies and 6 seeds each.

A surrogate run takes 1–5 minutes on one CPU core with random cameras or the
anchored planner, and 20–40 minutes with the greedy planners.

### Stable Diffusion

`colab/dreamfusion_planner.ipynb` runs the anchored planner end to end with
Stable Diffusion 1.5 as the teacher and CLIP as the view classifier. It needs
one GPU. `cluster/corgi_gpu.py` is the same code as a script, for a SLURM GPU
node.

## Data

The meshes come from the
[Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/):
the bunny (`bun_zipper_res2`) and the dragon (resolution level 4). They are
decimated and stored as `.npz` files in `data/`.
