"""F6c — a cauda R⁻² da correção a um laço é explicada por contratermos locais?

Modelo, para todos os raios e separações (R ≥ 4r) ao mesmo tempo:
    D_H4(r,R) = σ_t · D_gg(r,R) + γ · (2π a_ef) · D_tilt(r,R) + c_r · a_ef⁴ (R⁻⁴ − (2R)⁻⁴)
σ_t (tensão de bulk) e γ (tensão de linha) são universais; c_r é a parte R⁻⁴ por raio (o candidato a c₁).
Entrada: results/f6b_L512.json (com D_tilt). Saída: results/f6c_fit.json, results/f6c_counterterms.png
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = json.load(open("results/f6b_L512.json"))
d = src["radii"]; rho = src["rho"]
rs = sorted(d, key=float)
rows, y, tag = [], [], []
for k, r in enumerate(rs):
    v = d[r]; a = v["a_ef"]
    for R, DH, Dg, Dt in zip(v["R"], v["D_H4"], v["D_gg"], v["D_tilt"]):
        if R < 4 * float(r):
            continue
        row = np.zeros(2 + len(rs))
        row[0], row[1] = Dg, 2 * np.pi * a * Dt
        row[2 + k] = a**4 * (R**-4.0 - (2.0 * R) ** -4.0)
        rows.append(row); y.append(DH); tag.append((r, R))
A, y = np.array(rows), np.array(y)
w = 1 / np.abs(y)
sol, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
pred = A @ sol
res = (y - pred) / np.abs(y)
# modelo só com tensão de bulk (σ_t) + R⁻⁴, para comparação
sol1, *_ = np.linalg.lstsq((A[:, [0] + list(range(2, A.shape[1]))]) * w[:, None], y * w, rcond=None)
res1 = (y - A[:, [0] + list(range(2, A.shape[1]))] @ sol1) / np.abs(y)
out = dict(sigma_t=sol[0], gamma=sol[1], c_r=dict(zip(rs, sol[2:].tolist())),
           rel_residual_rms=float(np.sqrt(np.mean(res**2))), rel_residual_max=float(np.abs(res).max()),
           bulk_only=dict(sigma_t=sol1[0], rel_residual_rms=float(np.sqrt(np.mean(res1**2)))),
           rho_selfenergy=rho, n_points=len(y))
json.dump(out, open("results/f6c_fit.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, r in enumerate(rs):
    m = np.array([t[0] == r for t in tag])
    Rr = np.array([t[1] for t in tag])[m]
    ax[0].plot(Rr, -y[m] * Rr**2, "o", ms=3, color=f"C{k}", label=f"r={float(r):g}")
    ax[0].plot(Rr, -pred[m] * Rr**2, "-", lw=0.8, color=f"C{k}")
    ax[1].plot(Rr, res[m], "o-", ms=3, color=f"C{k}")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"$R/a_0$"); ax[0].set_ylabel(r"$-R^2 D_{H_4}$")
ax[0].legend(fontsize=6, ncol=2); ax[0].set_title(r"$\langle H_4\rangle$: dados (pontos) e contratermos + $R^{-4}$ (linhas)")
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xscale("log"); ax[1].set_xlabel(r"$R/a_0$"); ax[1].set_ylabel("resíduo relativo")
ax[1].set_title(f"σ_t={sol[0]:.4f}, γ={sol[1]:.4f}; rms {out['rel_residual_rms']:.1e}")
fig.tight_layout(); fig.savefig("results/f6c_counterterms.png", dpi=150)
