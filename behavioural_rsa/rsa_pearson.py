"""
Les 3 — groeps-gedrags-RSA zoals Costantino et al. 2026 Fig. 3.
=============================================================================
Volgt de fMRI-paper (gedrag).

Pipeline in dit bestand:
  0  imports / paden
  1  drie model-RDMs (stimuli.csv)
  2  pool 1-back-duels → count_e / count_n → rdm_e / rdm_n
  3  heatmaps + Pearson op onderste driehoek (780 paren, ruwe r en p)
  4  FDR Benjamini–Hochberg over de drie modellen, per groep, α = 0.05
  5  percentile bootstrap 10 000× over de 780 paren → 95% CI
  6  staafdiagram Fig. 3d-stijl (Engels)

Paper (Methods + Suppl. Table 2): pingouin.corr-stijl pair-bootstrap;
Ik doe dezelfde resampling in numpy/scipy. FDR per groep, niet over 6 tests.

Interpreter: eeg_thesis.
"""

# ---------------------------------------------------------------------------
# 0 — imports en paden
# ---------------------------------------------------------------------------
# Path, Agg, plt, np, pd, pearsonr
# later blok 4: from scipy.stats import false_discovery_control
# PTH_MAIN, BIDS, CSV, OUT, participants.tsv
# Wie mee: analysis_eligibility_behaviour == include (niet de EEG-flags)
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, false_discovery_control  # twee lijsten van 780 floats-> r en p

PTH_MAIN = Path(r"C:\Users\elise\eeg_thesis")
BIDS = PTH_MAIN / "BIDS"
CSV = BIDS / "stimuli" / "stimuli.csv"
PPT = BIDS / "participants.tsv" # wie expert/novice is en wie mag meetellen
OUT = BIDS / "derivatives" / "behavioural_rsa"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1 — drie model-RDMs (les 1, kort)
# ---------------------------------------------------------------------------
# CSV, sort trigger_id, binary_rdm, rdm_check / visual / strategy
stim = pd.read_csv(CSV)
stim = stim.sort_values("trigger_id").reset_index(drop=True) #leest de 40 stellingen. Elke rij is één bord. 
print(stim[["trigger_id", "check_status", "visual_pair", "strategy_id"]].head()) #je krijgt een lijst van kolomnamen; buitenste [] = geef me deze selectie uit de tabel en binnenste [] = dit zijn vier kolomnamen
print("n boards:", len(stim))

labels_check = stim["check_status"].to_numpy() #één kolom (Series): "C" of "NC" en die kolom als NumPy-rij van lengte 40, klaar voor labels[i] == labels[j] in blok 2
labels_visual = stim["visual_pair"].to_numpy()
labels_strategy = stim["strategy_id"].to_numpy()

def binary_rdm(labels):
    n = len(labels) #n=40
    rdm = np.zeros((n, n)) #je maakt een leeg 40x40-raster, allemaal 0.0 en ik vul de cellen
    for i in range (n): #dubbele lus. i = rij (bord i), j = kolom (bord j). Elke combinatie één keer: 40x40cellen
        for j in range (n):
            if i == j: #hetzelfde bord -> 0 (diagonaal)
                rdm[i, j] = 0
            elif labels [i] == labels[j]: #anders, zelfde label -> 0 ("gelijk" in dit model)
                rdm[i, j] = 0
            else: #anders -> 1 ("ongelijk")
                rdm[i, j] = 1 
    return rdm 

rdm_check = binary_rdm(labels_check)
rdm_visual = binary_rdm(labels_visual)
rdm_strategy = binary_rdm(labels_strategy)

n = rdm_check.shape[0] # check op slechts 1 RDM want als één matrix 40x40 is en symmetrisch, zijn de andere dat wss ook
print("shape:", rdm_check.shape)
print("unique pairs:", n * (n - 1) // 2) # // staat voor gehele deling 
print("diag 0?", np.allclose(np.diag(rdm_check), 0)) # de 40 diagonaalcellen moeten 0 zijn
print("symmetric?", np.allclose(rdm_check, rdm_check.T)) #rdm.T = spiegel; bij een RDM is (i,j) = (j,i); allclose(a,b) = "alle cellen nagenoeg gelijk"

# ---------------------------------------------------------------------------
# 2 — alle events, group-label, twee count-matrices
# ---------------------------------------------------------------------------
# per subject: zelfde pairs als rsa_behaviour.py
# if expert: count_e[win, lose] += 1
# if novice: count_n[win, lose] += 1
# daarna formule → rdm_e, rdm_n
# print n people, n comparisons per groep, n cells > 0 (minder gaten dan sub-01)

def collect_pairs(subject_id):
    eeg_dir = BIDS / subject_id / "eeg"
    event_files = sorted(
        eeg_dir.glob(f"{subject_id}_task-chess1back_run-*_events.tsv")
    )
    if not event_files:
        return None

    all_stim = []
    for events_file in event_files:
        df = pd.read_csv(events_file, sep="\t")
        stim = df[df["trial_type"] == "stimulus"].copy().reset_index(drop=True)
        stim["stim_id"] = pd.to_numeric(stim["stim_id"], errors="coerce")
        stim["prev_id"] = stim["stim_id"].shift(1)
        all_stim.append(stim)

    stim_all = pd.concat(all_stim, ignore_index=True)
    ok = stim_all["preference"].isin(
        ["current_preferred", "previous_preferred"]
    )
    return stim_all[ok & stim_all["prev_id"].notna()].copy()

def add_counts(count, pairs):
    for row in pairs.itertuples(index=False):
        cur = int(row.stim_id) - 1
        prv = int(row.prev_id) - 1 
        if row.preference == "current_preferred":
            count[cur, prv] += 1
        else: 
            count[prv, cur] += 1 

def rdm_from_count(count):
    n_board = count.shape[0]
    rdm = np.zeros((n_board, n_board), dtype=float)
    for i in range(n_board):
        for j in range(n_board):
            if i == j:
                continue
            n_comp = count[i, j] + count[j, i]
            if n_comp == 0:
                continue
            rdm[i, j] = abs(count[i, j] - count[j, i]) / n_comp
    return rdm

ppt = pd.read_csv(PPT, sep="\t")
keep = ppt[ppt["analysis_eligibility_behaviour"] == "include"].copy()
print("n people (behaviour include)", len(keep))
print(keep["group"].value_counts().to_string())

n_stim = 40
count_e = np.zeros((n_stim, n_stim), dtype=int)
count_n = np.zeros((n_stim, n_stim), dtype=int)
n_e = n_nov = 0 

for row in keep.itertuples(index=False):
    sid = row.participant_id
    grp = row.group
    pairs = collect_pairs(sid)
    if pairs is None or len(pairs) ==0:
        print("skip", sid)
        continue
    if grp == "expert": 
        add_counts(count_e, pairs)
        n_e += 1
    elif grp == "novice":
        add_counts(count_n, pairs)
        n_nov += 1 

rdm_e = rdm_from_count(count_e)
rdm_n = rdm_from_count(count_n)

print("n expert used", n_e, "comparisons", int(count_e.sum()))
print("n novice used", n_nov, "comparisons", int(count_n.sum()))
print("expert cells > 0", int((rdm_e > 0).sum()), "sym", np.allclose(rdm_e, rdm_e.T))
print("novice cells > 0", int((rdm_n > 0).sum()), "sym", np.allclose(rdm_n, rdm_n.T))

# ---------------------------------------------------------------------------
# 3 — twee heatmaps (Engels) + Pearson
# ---------------------------------------------------------------------------
# fig_beh_rdm_group.png
# tril k=-1 → 780; pearsonr(gedrag, model) × 3 × 2 groepen
# print r (en p); FDR en CI in blok 4–5

fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
panels = [
  (rdm_e, "Behavioural RDM (experts)"),
  (rdm_n, "Behavioural RDM (novices)")
]
for i, (ax, (rdm, title)) in enumerate(zip (axes, panels)):
    im = ax.imshow(rdm, cmap="YlGnBu", vmin=0, vmax=1, origin="upper") 
    ax.set_title(title)
    ax.set_xlabel("board")
    if i == 0: #is checkmate (linkse RDM)
        ax.set_ylabel("board")
    ax.set_xticks([0, 19, 39])
    ax.set_yticks([0, 19, 39])
    ax.set_xticklabels(["1", "20", "40"])
    ax.set_yticklabels(["1", "20", "40"])

fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.04, label="dissimilarity")
fig.suptitle("Pooled 1-back RDMs (0 = tie or never compared, 1 = always same winner)", fontsize=11)
out_png = OUT / "fig_beh_rdm_group.png"
fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print("saved", out_png)

ii, jj = np.tril_indices(n_stim, k=-1) # geeft twee arrays ii en jj: rij- en kolomnummers van alle cellen streng onder de diagonaal (k=-1 diagonaal eraf, lengte moet 780 zijn)
print("n unique pairs", len(ii))

# RSA: twee matrices -> één r (Kriegeskorte, Mur & Bandettini, 2008)
models = [ # is een lijst van (naam, matrix)
    ("checkmate", rdm_check),
    ("visual", rdm_visual),
    ("strategy", rdm_strategy)
]
beh = [ # is een lijst van (naam, matrix)
    ("expert", rdm_e),
    ("novice", rdm_n)
]

for grp_name, rdm_beh in beh: # buitenste for: eerst experts, dan novices
    v_beh = rdm_beh[ii, jj] # lijst van 780
    print("---", grp_name, "---")
    for mod_name, rdm_mod in models: # binnenste for: drie modellen, telkens pearsonr(v_beh, v_mod) -> r en RUWE p
        v_mod = rdm_mod[ii, jj] # lijst van 780
        r, p = pearsonr(v_beh, v_mod)
        print(mod_name, "r", r, "p", p)

# ---------------------------------------------------------------------------
# 4 — FDR (Benjamini–Hochberg) per groep, drie p’s
# ---------------------------------------------------------------------------
# from scipy.stats import false_discovery_control
# per groep: drie ruwe p → p_FDR; print r, p, p_FDR

print ("=== FDR (BH, three models, per group) ===")
for grp_name, rdm_beh in beh: # Buitenste for-loop: eerst expert, dan novice
    v_beh = rdm_beh[ii, jj]
    names, rs, ps = [], [], []
    for mod_name, rdm_mod in models: # binnenste for-loop: drie Pearson, resultaten in drie Python lijsten (names, rs, ps)
        r, p = pearsonr(v_beh, rdm_mod[ii, jj])
        names.append(mod_name)
        rs.append(r)
        ps.append(p)
    p_fdr = false_discovery_control(np.array(ps), method="bh") #np.array(ps) = de drie p's als NumPy-rij, want BH verwacht een array; false_discovery_control(  ,  ) geeft drie p_FDR in dezelfde volgorde.
    print("---", grp_name, "---")
    for name, r, p, pf in zip(names, rs, ps, p_fdr): # print per model r, ruwe p, p_FDR naast elkaar
        print(name, "r", r, "p", p, "p_FDR", pf)

# ---------------------------------------------------------------------------
# 5 — bootstrap 95% CI (paper: 10 000, percentile, over 780 paren)
# ---------------------------------------------------------------------------
# zelfde index op gedrag én model (paren met teruglegging)
# seed vast; eerst N_BOOT = 1000 om te testen, daarna 10 000
# percentielen 2.5 en 97.5
N_BOOT = 10000 # trek 10000 keer 780 paren met teruglegging (Hesterberg, 2015)
rng = np.random.default_rng(0) # vaste "dobbelsteen"
n_pair = len(ii)
rsa_rows = []

print("=== bootstrap 95% CI ( N_BOOT =", N_BOOT, ") ===")
for grp_name, rdm_beh in beh:
    v_beh = rdm_beh[ii, jj]
    for mod_name, rdm_mod in models: 
        v_mod = rdm_mod[ii, jj]
        r_obs, p_obs = pearsonr(v_beh, v_mod)
        boots = np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rng.integers(0, n_pair, size=n_pair)
            boots[b] = pearsonr(v_beh[idx], v_mod[idx]) [0]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(grp_name, mod_name, "r", r_obs, "CI", lo, hi)
        rsa_rows.append(
            {
                "group": grp_name,
                "model": mod_name,
                "r": r_obs,
                "p": p_obs,
                "ci_low": lo,
                "ci_high": hi
            }
        )

for grp_name in ("expert", "novice"):
    sub = [row for row in rsa_rows if row["group"] == grp_name]
    p_fdr = false_discovery_control(
        np.array([row["p"] for row in sub]), method="bh"
    )
    for row, pf in zip(sub, p_fdr):
        row["p_FDR"] = float(pf)

# ---------------------------------------------------------------------------
# 6 — staafdiagram Fig. 3d-stijl (Engels)
# ---------------------------------------------------------------------------
# 2 groepen × 3 modellen; error bars = bootstrap-CI
# sterren op p_FDR: * .05  ** .01  *** .001
# save fig_beh_rsa_group.png

tab = pd.DataFrame(rsa_rows)
tab = tab[["group", "model", "r", "ci_low", "ci_high", "p", "p_FDR"]]
out_csv = OUT / "table_beh_rsa_group.csv"
tab.to_csv(out_csv, index=False)
print(tab.to_string(index=False))
print("saved", out_csv)

# tabel-PNG 
def fmt_p(x):
    if x < 0.001:
        return "<.001"
    return f"{x:.3f}"

plot_order = ["checkmate", "visual", "strategy"]
labels = {
    "checkmate": "Checkmate",
    "visual": "Visual similarity",
    "strategy": "Strategy"
}

def grab(g, m):
    return tab[(tab["group"] == g) & (tab["model"] == m)].iloc[0]

header = [
    "Model",
    "Experts r",
    "Experts 95% CI",
    "Experts p",
    "Experts pFDR",
    "Novices r",
    "Novices 95% CI",
    "Novices p",
    "Novices pFDR",
]
body = []
for m in plot_order:
    e, n = grab("expert", m), grab("novice", m)
    body.append(
        [
            labels[m],
            f"{e['r']:.3f}",
            f"[{e['ci_low']:.3f}, {e['ci_high']:.3f}]",
            fmt_p(e["p"]),
            fmt_p(e["p_FDR"]),
            f"{n['r']:.3f}",
            f"[{n['ci_low']:.3f}, {n['ci_high']:.3f}]",
            fmt_p(n["p"]),
            fmt_p(n["p_FDR"]),
        ]
    )

fig_t, ax_t = plt.subplots(figsize=(12.0, 2.4))
ax_t.axis("off")
ax_t.set_title(
    "Behavioural RSA (pooled 1-back RDMs vs models; n = 780 pairs)",
    fontsize=11,
    pad=10,
)
tbl = ax_t.table(cellText=body, colLabels=header, loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1.0, 1.65)
widths = [0.16, 0.09, 0.16, 0.09, 0.10, 0.09, 0.16, 0.09, 0.10]
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#d0d0d0")
    cell.set_width(widths[c])
    if r == 0:
        cell.set_facecolor("#1562c0")
        cell.set_text_props(color="white", weight="bold")
    elif r % 2 == 0:
        cell.set_facecolor("#f4f7fb")
    else:
        cell.set_facecolor("white")
    if c == 0:
        cell.set_text_props(ha="left")
fig_t.text(
    0.5,
    0.02,
    "Pearson on the lower triangle. 95% CI: percentile bootstrap of stimulus pairs (10,000). "
    "pFDR: Benjamini–Hochberg within group.",
    ha="center",
    fontsize=7,
    color="0.35",
)
fig_t.tight_layout(rect=(0, 0.08, 1, 1))
out_tab = OUT / "fig_table_beh_rsa_group.png"
fig_t.savefig(out_tab, dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("saved", out_tab)

COLOR_EXPERT = "#1562c0"
COLOR_NOVICE = "#ea46ea"

fig, ax = plt.subplots(figsize=(7.2, 4.4))
x = np.arange(len(plot_order))
width = 0.36
for shift, grp_name, color in (
    (-width / 2, "expert", COLOR_EXPERT),
    (width / 2, "novice", COLOR_NOVICE)
):
    by_mod = {
        row["model"]: row
        for row in rsa_rows
        if row["group"] == grp_name
    }
    ys = [by_mod[m]["r"] for m in plot_order]
    yerr = np.array(
        [
            [
                by_mod[m]["r"] - by_mod[m]["ci_low"],
                by_mod[m]["ci_high"] - by_mod[m]["r"]
            ]
            for m in plot_order
        ]
    ).T
    ax.bar(
        x + shift,
        ys, 
        width,
        color=color,
        yerr=yerr,
        capsize=3,
        error_kw={"ecolor": "black", "elinewidth": 1},
        label=grp_name.capitalize() + "s"        
    )
    for xi, m in zip(x + shift, plot_order):
        row = by_mod[m]
        pf = row["p_FDR"]
        if pf < 0.001:
            mark = "***"
        elif pf < 0.01:
            mark = "**"
        elif pf < 0.05:
            mark = "*"
        else:
            mark = ""
        if not mark:
            continue
        y_star = row["ci_high"] + 0.02 if row["r"] >=0 else row["ci_low"] - 0.02
        va = "bottom" if row["r"] >= 0 else "top"
        ax.text(xi, y_star, mark, ha="center", va=va, fontsize=11)

ax.axhline(0, color="0.4", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels([labels[m] for m in plot_order])
ax.set_ylabel("Pearson r (behavioural RDM vs model)")
ax.set_ylim(-0.45, 0.90)
ax.legend(frameon=False)
ax.text(
    0.0,
    -0.18,
    "* pFDR < .05   ** pFDR < .01   *** pFDR < .001   (BH within group)",
    transform=ax.transAxes,
    fontsize=8,
    color="0.25"
)
fig.tight_layout()
out_bar = OUT / "fig_beh_rsa_group.png"
fig.savefig(out_bar, dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print("saved", out_bar)




