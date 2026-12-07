"""Generated from colab/dreamfusion_planner.ipynb by cluster/nb_to_script.py."""
import os, json, matplotlib
matplotlib.use("Agg")
OUT = os.environ.get("DF_OUT", "results/corgi")
os.makedirs(OUT, exist_ok=True)
# Colab already has torch, transformers and huggingface-hub; only add what is missing

import math, time, numpy as np, torch, torch.nn.functional as F

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CLIP_ID  = "openai/clip-vit-base-patch32"
PROMPT   = "a zoomed out DSLR photo of a corgi"   # Janus-prone: animals with a face
OBJ      = "corgi"                                # for the CLIP view prompts

ITERS     = 2000      # SDS steps per run
IMG       = 128       # render size; upsampled to 512 for the VAE
N_GAUSS   = 8192
GUIDANCE  = 50.0      # CFG scale for SDS (DreamFusion uses 100)
ANNEAL    = (0.3, 1200)   # t_max falls linearly 0.98 -> 0.3 over 1200 steps
INFO_EVERY = 50       # refresh h_i(c) and the render-based risk
SEEDS     = [int(x) for x in os.environ.get("DF_SEEDS", "0").split(",")]
POLICIES  = ["vanilla", "planner"]

def feats(o):
    # newer transformers return an output object instead of a tensor
    return o if torch.is_tensor(o) else o.pooler_output

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT  = torch.float16 if DEV == "cuda" else torch.float32
print(DEV, torch.__version__)

from diffusers import StableDiffusionPipeline, DDPMScheduler
from transformers import CLIPModel, CLIPTokenizer

pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=DT, safety_checker=None).to(DEV)
unet, vae, tok, txt = pipe.unet, pipe.vae, pipe.tokenizer, pipe.text_encoder
for m in (unet, vae, txt):
    m.requires_grad_(False)
sched = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
ABAR = sched.alphas_cumprod.to(DEV)            # \bar\alpha_t, t = 0..999

@torch.no_grad()
def embed(prompts):
    ids = tok(prompts, padding="max_length", max_length=tok.model_max_length,
              truncation=True, return_tensors="pt").input_ids.to(DEV)
    return txt(ids)[0]

VIEW_WORDS = ["front view", "side view", "back view"]
COND   = embed([f"{PROMPT}, {w}" for w in VIEW_WORDS])     # (3, 77, 768)
UNCOND = embed([""])[0]

clip = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=DT).to(DEV).eval()
ctok = CLIPTokenizer.from_pretrained(CLIP_ID)
CLIP_TEXT = [f"a photo of the front of a {OBJ}, its face toward the camera",
             f"a photo of the side of a {OBJ}, in profile",
             f"a photo of the back of a {OBJ}, seen from behind"]
with torch.no_grad():
    tf = feats(clip.get_text_features(**ctok(CLIP_TEXT, padding=True, return_tensors="pt").to(DEV)))
    CLIP_TF = F.normalize(tf.float(), dim=-1)
print("loaded")

AZ = np.arange(-180, 180, 10).astype(float)
POSES = [(a, e) for e in (0.0, 30.0) for a in AZ]          # index k = 36*e_idx + az_idx

def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0

def sector(az):                       # DreamFusion's view word: 0 front, 1 side, 2 back
    a = np.abs(wrap(az))
    return np.where(a <= 45, 0, np.where(a >= 135, 2, 1))

def cam_frame(az, el):
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0.0, 1.0], d); right /= np.linalg.norm(right)
    return d, right, np.cross(d, right)

EXTENT, CUT = 1.0, 3.5
_s = torch.linspace(-EXTENT, EXTENT, IMG, device=DEV)
_V, _U = torch.meshgrid(-_s, _s, indexing="ij")
PIX = torch.stack([_U.reshape(-1), _V.reshape(-1)], 1)     # (P, 2)
BG = torch.ones(3, device=DEV)

class Gaussians(torch.nn.Module):
    def __init__(self, n=N_GAUSS, seed=0, radius=0.6, scale=0.03):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        d = F.normalize(torch.randn(n, 3, generator=g), dim=1)
        r = radius * torch.rand(n, 1, generator=g) ** (1 / 3)           # filled ball
        self.mu = torch.nn.Parameter((d * r).to(DEV))
        self.log_s = torch.nn.Parameter(torch.full((n,), math.log(scale), device=DEV))
        self.op = torch.nn.Parameter(torch.full((n,), -1.0, device=DEV))
        self.col = torch.nn.Parameter((0.3 * torch.randn(n, 3, generator=g)).to(DEV))

    def render(self, az, el, weights=False):
        d, r, up = (torch.tensor(v, dtype=torch.float32, device=DEV) for v in cam_frame(az, el))
        order = torch.argsort(self.mu @ d, descending=True)             # nearest first
        mu = self.mu[order]
        uv = torch.stack([mu @ r, mu @ up], 1)
        s = torch.exp(self.log_s[order].clamp(max=math.log(0.12)))
        o, c = torch.sigmoid(self.op[order]), torch.sigmoid(self.col[order])
        with torch.no_grad():
            p_idx, j_idx = torch.nonzero(torch.cdist(PIX, uv.detach()) ** 2
                                         < (CUT * s.detach()[None]) ** 2, as_tuple=True)
        q = ((PIX[p_idx] - uv[j_idx]) ** 2).sum(1)
        a = (o[j_idx] * torch.exp(-q / (2 * s[j_idx] ** 2))).clamp(max=0.99)
        la = torch.log1p(-a)
        cs = torch.cumsum(la, 0)
        P = PIX.shape[0]
        cnt = torch.bincount(p_idx, minlength=P)
        start = torch.cumsum(cnt, 0) - cnt
        before = torch.where(start > 0, cs[(start - 1).clamp_min(0)], torch.zeros((), device=DEV))
        w = torch.exp(cs - la - before[p_idx]) * a                      # T_ip alpha_ip
        x = torch.zeros(P, 3, device=DEV).index_add(0, p_idx, w[:, None] * c[j_idx])
        x = x + torch.exp(torch.zeros(P, device=DEV).index_add(0, p_idx, la))[:, None] * BG
        x = x.reshape(IMG, IMG, 3).permute(2, 0, 1)                     # (3, H, W)
        if weights:
            h = torch.zeros(len(order), device=DEV).index_add(0, j_idx, (w ** 2).detach())
            out = torch.empty_like(h); out[order] = h
            return x, out
        return x

def make_opt(m):
    return torch.optim.Adam([dict(params=[m.col], lr=0.02), dict(params=[m.mu], lr=0.003),
                             dict(params=[m.op], lr=0.03), dict(params=[m.log_s], lr=0.005)],
                            betas=(0.9, 0.99))

def alpha_sigma(t):
    ab = ABAR[int(round(t * 999))].float()
    return ab.sqrt(), (1 - ab).sqrt()

def meas_noise(t, nu=0.1):            # R(t) = sigma^2 / alpha^2 + nu
    a, s = alpha_sigma(t)
    return float(s ** 2 / a ** 2) + nu

def sds(x, az, t):
    # x: (3, H, W) render in [0, 1] with grad. Returns (loss, x0_hat (3, H, W)).
    x512 = F.interpolate(x[None], (512, 512), mode="bilinear", align_corners=False)
    lat = vae.encode((x512 * 2 - 1).to(DT)).latent_dist.sample() * vae.config.scaling_factor
    ti = torch.tensor([int(round(t * 999))], device=DEV)
    eps = torch.randn_like(lat)
    zt = sched.add_noise(lat.detach(), eps, ti)
    cond = COND[int(sector(az))]                     # the view word, nothing else about c
    with torch.no_grad():
        e = unet(torch.cat([zt, zt]), torch.cat([ti, ti]),
                 encoder_hidden_states=torch.stack([cond, UNCOND])).sample
        e_hat = e[1] + GUIDANCE * (e[0] - e[1])
        a, s = alpha_sigma(t)
        x0_lat = (zt.float() - s * e_hat.float()) / a
        x0 = vae.decode((x0_lat / vae.config.scaling_factor).to(DT)).sample.float()
        x0 = F.interpolate(((x0 + 1) / 2).clamp(0, 1), (IMG, IMG), mode="area")[0]
    grad = torch.nan_to_num((1 - ABAR[ti]).float() * (e_hat.float() - eps.float()))
    target = (lat.float() - grad).detach()
    loss = 0.5 * F.mse_loss(lat.float(), target, reduction="sum")
    return loss, x0

CLIP_MEAN = torch.tensor([0.4815, 0.4578, 0.4082], device=DEV)[:, None, None]
CLIP_STD  = torch.tensor([0.2686, 0.2613, 0.2758], device=DEV)[:, None, None]
CLASS_ANG = np.array([0.0, 90.0, 180.0])

@torch.no_grad()
def clip_probs(X, tau=100.0, bs=256):
    # X: (B, 3, H, W) in [0, 1] -> (B, 3) p(front, side, back)
    out = []
    for i in range(0, len(X), bs):
        x = F.interpolate(X[i:i + bs].clamp(0, 1), (224, 224), mode="bilinear", align_corners=False)
        f = F.normalize(feats(clip.get_image_features(pixel_values=((x - CLIP_MEAN) / CLIP_STD).to(DT))).float(), dim=-1)
        out.append(torch.softmax(tau * f @ CLIP_TF.T, -1))
    return torch.cat(out)

def far_mask(az):                      # (len(az), 3): classes > 67.5 deg from the camera
    a = np.abs(wrap(np.atleast_1d(az)))[:, None]
    return np.abs(a - CLASS_ANG[None]) > 67.5

def wrong_mass(x0, az):
    p = clip_probs(x0[None])[0].cpu().numpy()
    return float(p[far_mask(az)[0]].sum())

class BeliefDir:
    def __init__(self, h, J0=1.0, snr=0.03):
        self.J0 = J0
        self.r = float(h.max()) / (snr * J0)
        self.h = h                                                    # (C, N)
        fr = [cam_frame(a, e) for a, e in POSES]
        self.E = torch.tensor(np.stack([np.stack([f[1], f[2]], 1) for f in fr]), dtype=torch.float32, device=DEV)
        self.P = torch.tensor(np.stack([np.eye(3) - np.outer(f[0], f[0]) for f in fr]), dtype=torch.float32, device=DEV)
        self.J = J0 * torch.eye(3, device=DEV).repeat(h.shape[1], 1, 1)

    def eer(self, R):
        S = torch.linalg.inv(self.J)
        B = torch.einsum("cap,nab,cbq->cnpq", self.E, S, self.E)
        s = self.h / (R * self.r)
        det = (1 + s * B[..., 0, 0]) * (1 + s * B[..., 1, 1]) - (s * B[..., 0, 1]) ** 2
        return 0.5 * torch.log2(det.clamp_min(1.0)).sum(1)

    def update(self, k, R, y):
        w = (1 - y) * self.h[k] / (R * self.r)
        self.J = self.J + w[:, None, None] * self.P[k][None]

    def anchored(self):                                               # K(c), bits
        dH = 0.5 * torch.log2((torch.linalg.det(self.J) / self.J0 ** 3).clamp_min(1.0))
        return (self.h @ dH / self.r).cpu().numpy()

class AnchorRisk:
    def __init__(self, a0=(0.0, 0.0, 0.0), b0=1.0, s0=1.0, lam=0.995):
        self.onehot = np.eye(3)[sector(np.array([p[0] for p in POSES]))]
        self.mu = np.array([*a0, b0], float)
        self.Lam0 = np.eye(4) / s0 ** 2; self.Lam = self.Lam0.copy(); self.lam = lam

    def feats(self, K, R):
        return np.column_stack([self.onehot, -np.log1p(K / R)])

    def sample(self, K, R, rng):
        w = rng.multivariate_normal(self.mu, np.linalg.inv(self.Lam)); w[3] = max(w[3], 0.0)
        return 1 / (1 + np.exp(-self.feats(K, R) @ w))

    def update(self, k, K, R, y):
        f = np.append(self.onehot[k], -np.log1p(K[k] / R))
        self.Lam = self.lam * self.Lam + (1 - self.lam) * self.Lam0          # forget toward prior
        p = 1 / (1 + np.exp(-f @ self.mu))
        self.Lam = self.Lam + p * (1 - p) * np.outer(f, f)
        self.mu = self.mu + np.linalg.solve(self.Lam, f) * (y - p); self.mu[3] = max(self.mu[3], 0.0)

T_MIN, T_MAX = 0.02, 0.98

def run(policy, seed=0, iters=ITERS, log_every=250):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Gaussians(seed=seed); opt = make_opt(model)
    bel, risk = None, (AnchorRisk() if policy == "planner" else None)
    hist = dict(k=[], t=[], y=[])
    t0 = time.time()
    for it in range(iters):
        if policy == "planner" and it % INFO_EVERY == 0:
            with torch.no_grad():
                outs = [model.render(a, e, weights=True) for a, e in POSES]
            h = torch.stack([o[1] for o in outs])
            if bel is None:
                bel = BeliefDir(h)
            else:
                bel.h = h
        t_hi = max(ANNEAL[0], T_MAX - (T_MAX - ANNEAL[0]) * it / ANNEAL[1])
        t = rng.uniform(T_MIN, t_hi)                      # DreamFusion draws t; we only read it
        if policy == "planner":
            R = meas_noise(t)
            K = bel.anchored()
            pj = risk.sample(K, R, rng)
            V = np.clip(1 - pj, 0, None) * bel.eer(R).cpu().numpy()
            k = int(rng.choice(len(POSES), p=V / V.sum())) if V.sum() > 0 else int(rng.integers(len(POSES)))
        else:
            k = int(rng.integers(len(POSES)))
        az, el = POSES[k]
        x = model.render(az, el)
        loss, x0 = sds(x, az, t)
        opt.zero_grad(); loss.backward(); opt.step()
        y = wrong_mass(x0, az)
        if policy == "planner":
            bel.update(k, R, y); risk.update(k, K, R, y)
        hist["k"].append(k); hist["t"].append(t); hist["y"].append(y)
        if (it + 1) % log_every == 0:
            print(f"{policy} s{seed} it {it+1}: mean y(last {log_every}) = "
                  f"{np.mean(hist['y'][-log_every:]):.2f}, {time.time()-t0:.0f}s")
    return model, hist

import imageio

@torch.no_grad()
def turntable(model, el=0.0):
    return torch.stack([model.render(a, el) for a in AZ])            # (36, 3, H, W)

def outcome(model):
    X = turntable(model)
    p = clip_probs(X).cpu().numpy()
    face = (p[:, 0] > 0.5) & (p.argmax(1) == 0)
    a = np.abs(AZ)
    front, back = face[a <= 45].any(), face[a >= 120].any()
    lab = "janus" if front and back else "one face" if front else "back face only" if back else "no face"
    return lab, p[:, 0], X

def save_gif(frames_list, names, path):
    rows = []
    for i in range(36):
        tiles = [(f[(i + 18) % 36].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                 for f in frames_list]                                  # start at the front (AZ[18] = 0)
        rows.append(np.concatenate(tiles, 1))
    imageio.mimsave(path, rows, duration=0.12, loop=0)
    return path

results = {}
for seed in SEEDS:
    for pol in POLICIES:
        model, hist = run(pol, seed)
        lab, pf, X = outcome(model)
        results[(pol, seed)] = dict(model=model, hist=hist, label=lab, p_front=pf, frames=X)
        print(f"==> {pol} seed {seed}: {lab}; p(front) at back = {pf[np.abs(AZ) >= 150].mean():.2f}")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
for (pol, seed), r in results.items():
    ax[0].plot(AZ, r["p_front"], "-o", ms=3, label=f"{pol} s{seed} ({r['label']})")
    k = np.array(r["hist"]["k"]) % 36; t = np.array(r["hist"]["t"])
    ax[1].scatter(t, np.abs(AZ[k]), s=2, alpha=0.3, label=pol)
ax[0].set_xlabel("azimuth (deg)"); ax[0].set_ylabel("CLIP p(front)"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("noise level t"); ax[1].set_ylabel("|camera azimuth| chosen (deg)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/curves.png", dpi=150)

for seed in SEEDS:
    path = save_gif([results[(p, seed)]["frames"] for p in POLICIES], POLICIES, f"{OUT}/turntable_s{seed}.gif")
    print("left:", POLICIES[0], " right:", POLICIES[1])
    print('saved', path)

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
