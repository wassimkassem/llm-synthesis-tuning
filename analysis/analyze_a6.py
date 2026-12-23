#!/usr/bin/env python3
"""E6693 project (team vertex) - follow-up arm A6 (LLM proposer started from the full envelope) and the
default-flow baseline table. Usage: python analyze_a6.py <main data dir> <A6 data dir> <out dir>"""
import json, sys, csv, random, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC, SRC6, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N, SEEDS = 60, range(5)
NAME = {"A1": "Random", "A2": "TPE", "A2E": "TPE, envelope", "A3": "TPE + rules", "A4": "TPE + LLM",
        "A5": "TPE + LLM, placebo", "A6": "TPE + LLM, envelope"}
COL = {"A2": "#257de0", "A2E": "#00b894", "A4": "#f47230", "A6": "#7b4fd6"}


def load(root, arm):
    return {s: [json.loads(l) for l in open(root / "runs" / f"{arm}_s{s}" / "trials.jsonl") if l.strip()] for s in SEEDS}


runs = {a: load(SRC, a) for a in ("A1", "A2", "A2E", "A3", "A4", "A5")}
runs["A6"] = load(SRC6, "A6")
assert all(len(r) == N for a in runs.values() for r in a.values())
fin = {a: [runs[a][s][-1]["best_J"] for s in SEEDS] for a in runs}
M = {}
def mac(k, v): M[k] = v


def boot(x, y, n=20000, seed=6693):
    r = random.Random(seed); d = [i - j for i, j in zip(x, y)]; m = []
    for _ in range(n):
        m.append(sum(d[r.randrange(len(d))] for _ in d) / len(d))
    m.sort()
    return st.mean(d), m[int(0.025 * n)], m[int(0.975 * n) - 1]


f6 = fin["A6"]
mac("meanAsix", f"{st.mean(f6):.4f}"); mac("medAsix", f"{st.median(f6):.4f}")
mac("bestAsix", f"{min(f6):.4f}"); mac("worstAsix", f"{max(f6):.4f}")
for ref, k in (("A2E", "twoE"), ("A2", "two"), ("A4", "four")):
    d, lo, hi = boot(f6, fin[ref])
    mac(f"dsix{k}", f"{d:+.4f}".replace("-", "$-$")); mac(f"cilosix{k}", f"{lo:+.4f}".replace("-", "$-$"))
    mac(f"cihisix{k}", f"{hi:+.4f}".replace("-", "$-$"))
    mac(f"sixbetter{k}", str(sum(a < b - 1e-12 for a, b in zip(f6, fin[ref]))))
mac("sixpctfour", f"{100 * (1 - st.mean(f6) / st.mean(fin['A4'])):.1f}")

# shared startup with A2E, new syntheses, cost
old = {r["hash"] for a in runs if a != "A6" for rows in runs[a].values() for r in rows}
h6 = {r["hash"] for rows in runs["A6"].values() for r in rows}
mac("sixnew", str(len(h6 - old))); mac("sixtrials", str(sum(len(r) for r in runs["A6"].values())))
shared = [next((i for i in range(N) if runs["A6"][s][i]["hash"] != runs["A2E"][s][i]["hash"]), N) for s in SEEDS]
mac("sixshared", str(min(shared)))
mac("sixerrors", str(sum(r["status"] == "tool_error" for rows in runs["A6"].values() for r in rows)))
mac("sixbelowninety", str(sum(r["J"] < 0.90 for rows in runs["A6"].values() for r in {x["hash"]: x for x in rows}.values())))

# what the proposer did from the envelope
ups = {s: [json.loads(l) for l in open(SRC6 / "runs" / f"A6_s{s}" / "bounds_log.jsonl")] for s in SEEDS}
allu = [u for v in ups.values() for u in v]
mac("sixups", str(len(allu))); mac("sixfallbacks", str(sum(u["source"] == "fallback" for u in allu)))
mac("sixrejected", str(sum(u["n_rejected"] for u in allu)))
mac("sixkeptmed", str(sum("medium" in u["external"]["OPT_EFF"] for u in allu)))
mac("sixkeptmedfinal", str(sum("medium" in v[-1]["external"]["OPT_EFF"] for v in ups.values())))
mac("sixdropextreme", str(sum("extreme" not in v[-1]["external"]["OPT_EFF"] for v in ups.values())))
vols = [v[-1]["volume"] for v in ups.values()]
mac("sixvolmin", f"{100 * min(vols):.1f}"); mac("sixvolmax", f"{100 * max(vols):.1f}")
flo = [v[-1]["external"]["clk_period"][0] for v in ups.values()]; fhi = [v[-1]["external"]["clk_period"][1] for v in ups.values()]
mac("sixclklo", f"{min(flo)}--{max(flo)}"); mac("sixclkhi", f"{min(fhi)}--{max(fhi)}")
bestcfg = [min(runs["A6"][s], key=lambda r: r["J"])["config"] for s in SEEDS]
mac("sixbestmed", str(sum(c["OPT_EFF"] == "medium" for c in bestcfg)))
mac("sixbestnoret", str(sum(not c["retime"] for c in bestcfg)))
mac("sixbestbelowseed", str(sum(c["clk_period"] < 300 for c in bestcfg)))
mac("sixbestclk", f"{min(c['clk_period'] for c in bestcfg):.0f}--{max(c['clk_period'] for c in bestcfg):.0f}")

# ---------- baseline table: every arm against the default flow (J = 1 by construction) ----------
sb = list(csv.DictReader(open(OUT / "stageb_results.csv")))
def routed(arm, camp):
    v = [float(r["J_B"]) for r in sb if r["campaign"] == camp and any(x.rsplit("_s", 1)[0] == arm for x in r["best_of_runs"].split(";") if x)]
    assert len(v) == 5, (arm, camp, len(v))
    return st.mean(v)
camps = sorted({r["campaign"] for r in sb})
L = [r"Default flow & 1.0000 & -- & 1.000 & -- & 1.000 & -- \\", r"\midrule"]
pct = lambda j: f"{100 * (1 - j):+.1f}".replace("-", "$-$").replace("+", "")
for a in ("A1", "A2", "A2E", "A3", "A4", "A5", "A6"):
    m = st.mean(fin[a]); cells = [f"{a} {NAME[a]}", f"{m:.4f}", pct(m)]
    for camp in ("typ", "flow"):
        j = routed(a, camp) if a != "A6" else None
        cells += ([f"{j:.3f}", pct(j)] if j is not None else ["n/r", "n/r"])
    line = " & ".join(cells) + r" \\"
    L.append(line)
    k = a.replace("2E", "twoE").replace("1", "one").replace("2", "two").replace("3", "three").replace("4", "four").replace("5", "five").replace("6", "six")
    mac(f"gain{k}", f"{100 * (1 - m):.1f}")
(OUT / "tables" / "baseline.tex").write_text("\n".join(L) + "\n")
allbest = min(min(v) for v in fin.values())
mac("gainbestdesign", f"{100 * (1 - allbest):.1f}"); mac("bestdesignJ", f"{allbest:.4f}")

# per-seed table for the envelope pair and the seed-range pair
L = []
for s in SEEDS:
    row = [fin[a][s] for a in ("A2", "A4", "A2E", "A6")]; b = min(row)
    L.append(f"{s} & " + " & ".join((r"\textbf{%.4f}" % v) if abs(v - b) < 1e-12 else f"{v:.4f}" for v in row) + r" \\")
L.append(r"\midrule")
L.append("Mean & " + " & ".join(f"{st.mean(fin[a]):.4f}" for a in ("A2", "A4", "A2E", "A6")) + r" \\")
(OUT / "tables" / "a6_seeds.tex").write_text("\n".join(L) + "\n")

# ---------- figure: convergence with the baseline, and A6 bounds ----------
INK, MUT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": MUT, "axes.labelcolor": INK,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.15, 1]})
xs = list(range(1, N + 1))
for a in ("A2", "A4", "A2E", "A6"):
    c = [st.median(runs[a][s][i]["best_J"] for s in SEEDS) for i in range(N)]
    ax.plot(xs, c, color=COL[a], lw=1.8 if a == "A6" else 1.3, label=f"{a} {NAME[a]}", ls="-" if a in ("A6", "A2E") else (0, (4, 1.5)))
ax.axhline(1.0, color=INK, lw=0.9, ls="--"); ax.text(59, 1.003, "default flow (J = 1)", ha="right", va="bottom", fontsize=6.5, color=INK)
ax.axvline(12, color=MUT, lw=0.6, ls=":")
ax.set_xlabel("Trials (Genus runs)"); ax.set_ylabel("Median best J so far"); ax.set_xlim(1, 60); ax.set_ylim(0.87, 1.02)
ax.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.84))
for s in SEEDS:
    v = ups[s]; x = [0] + [u["update"] for u in v]
    lo = [240] + [u["external"]["clk_period"][0] for u in v]; hi = [600] + [u["external"]["clk_period"][1] for u in v]
    bx.fill_between(x, lo, hi, step="post", alpha=0.10, color=COL["A6"], lw=0)
    bx.step(x, lo, where="post", color=COL["A6"], lw=1.0); bx.step(x, hi, where="post", color=COL["A6"], lw=1.0, alpha=0.6)
    bx.text(x[-1] + 0.1, lo[-1], f"s{s}", fontsize=5.5, color=INK, va="center")
bx.axhspan(300, 460, color="#000000", alpha=0.05, lw=0); bx.text(5.7, 452, "seed range", ha="right", va="top", fontsize=6, color=MUT)
bx.set_xlabel("Update"); bx.set_ylabel("A6 clk_period bounds (ps)"); bx.set_xlim(0, 5.8)
fig.tight_layout(); fig.savefig(OUT / "img" / "a6.pdf"); plt.close(fig)

# appendix table: one row per A6 run
L = []
for s in SEEDS:
    rows = runs["A6"][s]; b = min(rows, key=lambda r: r["J"]); c = b["config"]; e = ups[s][-1]["external"]
    L.append(f"{s} & {b['J']:.4f} & {rows.index(b) + 1} & {c['clk_period']:.0f} & {c['max_trans_frac']:.2f} & {c['OPT_EFF']} & "
             f"{'on' if c['retime'] else 'off'} & {e['clk_period'][0]}--{e['clk_period'][1]} & {', '.join(e['OPT_EFF'])} & {100 * ups[s][-1]['volume']:.1f} \\\\")
(OUT / "tables" / "a6_detail.tex").write_text("\n".join(L) + "\n")

(OUT / "stats_a6.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print("\n".join(f"{k} = {v}" for k, v in sorted(M.items()))); print(open(OUT / "tables" / "baseline.tex").read())
