"""Figura e ajuste da F6b a partir de results/f6b_L512.json."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("results/f6b_L512.json"))["radii"]
rs = sorted(d, key=float)
a = np.array([d[r]["a_ef"] for r in rs]); x = 1 / a
A = np.array([d[r]["Ahat_ren"][-1] for r in rs]); AH = np.array([d[r]["Ahat_H4"][-1] for r in rs])
s = slice(-5, None)
p1, p2 = np.polyfit(x[s], A[s], 1), np.polyfit(x[s], A[s], 2)
pl = np.polyfit(np.log(x[s]), np.log(A[s]), 1)
fit = dict(linear_intercept=p1[1], quadratic_intercept=p2[2], power_law_exponent=pl[0],
           local_log_slopes=(np.diff(np.log(A)) / np.diff(np.log(x))).tolist(), r=rs, a_ef=a.tolist(), Ahat_ren=A.tolist())
json.dump(fit, open("results/f6b_fit.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
for r in rs:
    ax[0].plot(d[r]["R"], d[r]["Ahat_ren"], "o-", ms=3, label=f"r={float(r):g}")
ax[0].set_xscale("log"); ax[0].set_xlabel(r"$R/a_0$"); ax[0].set_ylabel(r"$\hat A=-R^2D/(0.75\,a_{ef}^4)$")
ax[0].legend(fontsize=6, ncol=2); ax[0].set_title("cauda após contratermo de tensão, L=512")
xx = np.linspace(0, x.max(), 100)
ax[1].plot(x, A, "o", label="ren")
ax[1].plot(xx, np.polyval(p1, xx), "-", lw=0.8, label=f"linear: {p1[1]:.3f}")
ax[1].plot(xx, np.polyval(p2, xx), "--", lw=0.8, label=f"quadr.: {p2[2]:.3f}")
ax[1].plot(xx[1:], np.exp(np.polyval(pl, np.log(xx[1:]))), ":", lw=1, label=rf"$\propto x^{{{pl[0]:.2f}}}$")
ax[1].set_xlim(0, None); ax[1].set_ylim(0, None)
ax[1].set_xlabel(r"$a_0/a_{ef}$"); ax[1].set_ylabel(r"$\hat A$ (maior R)"); ax[1].legend(fontsize=7)
ax[1].set_title("limite contínuo")
fig.tight_layout(); fig.savefig("results/f6b_continuum_limit.png", dpi=150)
print(json.dumps({k: v for k, v in fit.items() if k in ("linear_intercept", "quadratic_intercept", "power_law_exponent")}, indent=1))
