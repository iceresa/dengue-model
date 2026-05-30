import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Grupos etarios ──────────────────────────────────────────────────────────
GROUPS = [
    {"name": "0–3",   "N": 500,  "I0": 2,  "alpha": 0.10, "delta": 0.08, "gamma": 0.04, "mu": 0.0003, "omega": 0.0050},
    {"name": "3–15",  "N": 1200, "I0": 8,  "alpha": 0.25, "delta": 0.20, "gamma": 0.06, "mu": 0.0001, "omega": 0.0005},
    {"name": "15–25", "N": 1500, "I0": 15, "alpha": 0.35, "delta": 0.30, "gamma": 0.07, "mu": 0.0001, "omega": 0.0003},
    {"name": "25–60", "N": 2000, "I0": 20, "alpha": 0.40, "delta": 0.35, "gamma": 0.07, "mu": 0.0002, "omega": 0.0008},
    {"name": "60–70", "N": 800,  "I0": 5,  "alpha": 0.20, "delta": 0.15, "gamma": 0.05, "mu": 0.0008, "omega": 0.0030},
    {"name": "70–90", "N": 500,  "I0": 3,  "alpha": 0.12, "delta": 0.08, "gamma": 0.03, "mu": 0.0020, "omega": 0.0080},
]
nG = len(GROUPS)

# ── Parámetros ───────────────────────────────────────────────────────────────
Nm    = 5000
I0m   = 100
muv   = 0.10
T     = 200
h     = 0.5
tstar = 15
phi   = 0.70

COLORS      = ["#7F77DD", "#378ADD", "#1D9E75", "#639922", "#BA7517", "#D85A30"]
SCEN_COLORS = ["#888780"] + COLORS


# ── Estado inicial ───────────────────────────────────────────────────────────
def initial_state():
    y = []
    for g in GROUPS:
        y += [g["N"] - g["I0"], g["I0"], 0.0]
    y.append(float(I0m))
    return np.array(y, dtype=float)


# ── Derivadas ────────────────────────────────────────────────────────────────
def deriv(y, Nm, muv):
    dy  = np.zeros_like(y)
    Iv  = y[nG * 3]
    foi_v = sum(GROUPS[i]["delta"] * y[i*3+1] / GROUPS[i]["N"] for i in range(nG))
    for i, g in enumerate(GROUPS):
        S, I = y[i*3], y[i*3+1]
        inf        = g["alpha"] * S * Iv / Nm
        dy[i*3]   = -inf - g["mu"] * S
        dy[i*3+1] = +inf - g["gamma"] * I - g["mu"] * I - g["omega"] * I
        dy[i*3+2] = +g["gamma"] * I - g["mu"] * y[i*3+2]
    dy[nG*3] = (Nm - Iv) * foi_v - muv * Iv
    return dy


# ── RK4 ──────────────────────────────────────────────────────────────────────
def rk4_step(y, h, Nm, muv):
    k1 = deriv(y, Nm, muv)
    k2 = deriv(y + h/2 * k1, Nm, muv)
    k3 = deriv(y + h/2 * k2, Nm, muv)
    k4 = deriv(y + h   * k3, Nm, muv)
    yn = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
    for i in range(nG):
        yn[i*3] = np.clip(yn[i*3], 0, GROUPS[i]["N"])
    yn[nG*3] = np.clip(yn[nG*3], 0, Nm)
    return np.maximum(yn, 0)


# ── Simulación ───────────────────────────────────────────────────────────────
def simulate(vacc_idx=-1):
    steps       = round(T / h)
    tstar_step  = round(tstar / h)
    y           = initial_state()

    t_arr  = []
    tot_I  = []
    cum_I  = []        # infectados acumulados (integral de I total)
    cum_D  = []
    I_by_g = [[] for _ in range(nG)]
    Iv_arr = []

    cum_deaths  = 0.0
    cum_infect  = 0.0
    peak_I      = 0.0

    for i in range(steps + 1):
        if i == tstar_step and vacc_idx >= 0:
            dS = y[vacc_idx*3] * phi
            y[vacc_idx*3]   -= dS
            y[vacc_idx*3+2] += dS

        Iv      = y[nG*3]
        total_I = sum(y[j*3+1] for j in range(nG))

        cum_deaths += sum(
            (GROUPS[j]["mu"] * (y[j*3] + y[j*3+1] + y[j*3+2])
             + GROUPS[j]["omega"] * y[j*3+1]) * h
            for j in range(nG)
        )
        cum_infect += total_I * h

        if i % 2 == 0:
            t_arr.append(i * h)
            tot_I.append(total_I)
            cum_I.append(cum_infect)
            cum_D.append(cum_deaths)
            Iv_arr.append(Iv)
            for j in range(nG):
                I_by_g[j].append(y[j*3+1])

        if total_I > peak_I:
            peak_I = total_I

        y = rk4_step(y, h, Nm, muv)

    return {
        "t":       np.array(t_arr),
        "tot_I":   np.array(tot_I),
        "cum_I":   np.array(cum_I),
        "cum_D":   np.array(cum_D),
        "I_by_g":  [np.array(s) for s in I_by_g],
        "Iv":      np.array(Iv_arr),
        "peak_I":  peak_I,
        "final_I": cum_infect,
        "final_D": cum_deaths,
    }


# ── Correr escenarios ────────────────────────────────────────────────────────
scenarios = [{"label": "Sin vacuna", "vacc_idx": -1}] + \
            [{"label": f"Vacc {g['name']}", "vacc_idx": i} for i, g in enumerate(GROUPS)]

results = [simulate(s["vacc_idx"]) for s in scenarios]
base    = results[0]

labels_b   = [s["label"] for s in scenarios[1:]]
red_peak   = [(base["peak_I"]  - r["peak_I"])  / base["peak_I"]  * 100 for r in results[1:]]
red_cumI   = [(base["final_I"] - r["final_I"]) / base["final_I"] * 100 for r in results[1:]]
red_death  = [(base["final_D"] - r["final_D"]) / base["final_D"] * 100 for r in results[1:]]


# ════════════════════════════════════════════════════════════════════════════
# Figura 1 — Simulación base
# ════════════════════════════════════════════════════════════════════════════
fig1, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
fig1.suptitle("Simulación base — Dengue SIR (6 grupos etarios + mosquito SI)",
              fontsize=13, y=0.99)

ax1, ax2, ax3 = axes

for j, g in enumerate(GROUPS):
    ax1.plot(base["t"], base["I_by_g"][j] / g["N"] * 100,
             color=COLORS[j], linewidth=1.8, label=g["name"])
ax1.axvline(tstar, color="#aaa", linestyle="--", linewidth=1, label=f"t* = {tstar}")
ax1.set_ylabel("% infectados del grupo", fontsize=10)
ax1.set_title("Infectados por grupo etario", fontsize=10)
ax1.legend(fontsize=9, ncol=4, loc="upper right")
ax1.grid(True, alpha=0.25); ax1.spines[["top","right"]].set_visible(False)

ax2.fill_between(base["t"], base["Iv"] / Nm * 100, color="#888780", alpha=0.3)
ax2.plot(base["t"], base["Iv"] / Nm * 100, color="#888780", linewidth=1.5)
ax2.set_ylabel("% mosquitos infectados", fontsize=10)
ax2.set_title("Mosquitos infectados (Iv)", fontsize=10)
ax2.grid(True, alpha=0.25); ax2.spines[["top","right"]].set_visible(False)

ax3.plot(base["t"], base["cum_D"], color="#D85A30", linewidth=1.8)
ax3.set_ylabel("Muertes acumuladas", fontsize=10)
ax3.set_xlabel("Días", fontsize=10)
ax3.set_title("Mortalidad acumulada", fontsize=10)
ax3.grid(True, alpha=0.25); ax3.spines[["top","right"]].set_visible(False)

plt.tight_layout()
fig1.savefig("/mnt/user-data/outputs/dengue_base.png", dpi=150, bbox_inches="tight")
print("Figura 1 guardada.")


# ════════════════════════════════════════════════════════════════════════════
# Figura 2 — Comparación de vacunación + efectividad (3 métricas)
# ════════════════════════════════════════════════════════════════════════════
fig2 = plt.figure(figsize=(13, 13))
gs   = gridspec.GridSpec(4, 1, hspace=0.45, height_ratios=[1.2, 1.2, 1, 1])

ax_I  = fig2.add_subplot(gs[0])
ax_D  = fig2.add_subplot(gs[1], sharex=ax_I)
ax_b1 = fig2.add_subplot(gs[2])
ax_b2 = fig2.add_subplot(gs[3])

fig2.suptitle(
    f"Comparación de estrategias de vacunación  |  φ = {phi*100:.0f}%  |  t* = día {tstar}",
    fontsize=13, y=0.995
)

# Curvas temporales
for s, r, c in zip(scenarios, results, SCEN_COLORS):
    lw = 2.2 if s["vacc_idx"] < 0 else 1.5
    ls = "--"  if s["vacc_idx"] < 0 else "-"
    ax_I.plot(r["t"], r["tot_I"], color=c, linewidth=lw, linestyle=ls, label=s["label"])
    ax_D.plot(r["t"], r["cum_D"], color=c, linewidth=lw, linestyle=ls)

for ax in [ax_I, ax_D]:
    ax.axvline(tstar, color="#bbb", linestyle=":", linewidth=1)
    ax.grid(True, alpha=0.25)
    ax.spines[["top","right"]].set_visible(False)

ax_I.set_ylabel("Infectados totales", fontsize=10)
ax_I.set_title("Infectados totales por escenario", fontsize=10)
ax_I.legend(fontsize=8, ncol=4, loc="upper right")
ax_D.set_ylabel("Muertes acumuladas", fontsize=10)
ax_D.set_xlabel("Días", fontsize=10)
ax_D.set_title("Mortalidad acumulada por escenario", fontsize=10)

# ── Barras: efectividad en pico y contagios acumulados ───────────────────
x  = np.arange(len(labels_b))
w  = 0.35

bars_pk = ax_b1.bar(x - w/2, red_peak,  w, color=COLORS, alpha=0.90, label="↓ pico infectados")
bars_ci = ax_b1.bar(x + w/2, red_cumI,  w, color=COLORS, alpha=0.45,
                    edgecolor=COLORS, linewidth=1.2, label="↓ contagios acumulados")

ax_b1.set_xticks(x); ax_b1.set_xticklabels(labels_b, fontsize=9)
ax_b1.set_ylabel("Reducción (%)", fontsize=10)
ax_b1.set_title("Efectividad en contagios — pico y acumulado", fontsize=10)
ax_b1.legend(fontsize=9, loc="upper right")
ax_b1.grid(True, axis="y", alpha=0.25)
ax_b1.spines[["top","right"]].set_visible(False)

# Etiquetas de valor en barras de pico
for bar, val in zip(bars_pk, red_peak):
    if val > 0.05:
        ax_b1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

# ── Barras: efectividad en muertes ───────────────────────────────────────
bars_dm = ax_b2.bar(x, red_death, 0.55, color=COLORS, alpha=0.85, label="↓ muertes acumuladas")

ax_b2.set_xticks(x); ax_b2.set_xticklabels(labels_b, fontsize=9)
ax_b2.set_ylabel("Reducción (%)", fontsize=10)
ax_b2.set_title("Efectividad en mortalidad", fontsize=10)
ax_b2.legend(fontsize=9, loc="upper right")
ax_b2.grid(True, axis="y", alpha=0.25)
ax_b2.spines[["top","right"]].set_visible(False)

for bar, val in zip(bars_dm, red_death):
    ax_b2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
fig2.savefig("/mnt/user-data/outputs/dengue_vacunacion.png", dpi=150, bbox_inches="tight")
print("Figura 2 guardada.")


# ── Resumen consola ──────────────────────────────────────────────────────
print("\n── Resumen ─────────────────────────────────────────────────────────────")
print(f"{'Escenario':<18} {'Pico I':>8} {'↓ pico':>8} {'Cum I':>10} {'↓ cum I':>8} {'Muertes':>9} {'↓ muertes':>10}")
print("─" * 75)
for s, r in zip(scenarios, results):
    rp = "—"     if r is base else f"{(base['peak_I'] -r['peak_I']) /base['peak_I'] *100:.1f}%"
    ri = "—"     if r is base else f"{(base['final_I']-r['final_I'])/base['final_I']*100:.1f}%"
    rd = "—"     if r is base else f"{(base['final_D']-r['final_D'])/base['final_D']*100:.1f}%"
    print(f"{s['label']:<18} {r['peak_I']:>8.0f} {rp:>8} {r['final_I']:>10.0f} {ri:>8} {r['final_D']:>9.1f} {rd:>10}")

plt.show()
