"""Figures for thesis. Reads the CSV from lesson 6. Run beh_standard.py first."""
from pathlib import Path
import pandas as pd # CSV naar tabel
import numpy as np
import matplotlib
matplotlib.use("Agg") #teken zonder venster (alleen bestand schrijven). Moet voor pyplot
import matplotlib.pyplot as plt #staven, punten, opslaan
from scipy.stats import t as student_t  # voor 95% CI rond het groepsgemiddelde

#Pad en kleuren (zo blijven de kleuren per groep consistent)
PTH_MAIN = Path(r"C:\Users\elise\eeg_thesis")
OUT_DIR = PTH_MAIN / "BIDS" / "derivatives" / "behavioural_standard"
COLOR_EXPERT = "#1562c0"
COLOR_NOVICE = "#ea46ae"
group_table = pd.read_csv(OUT_DIR / "group_table.csv") #lees de tabel van les 6: één rij per persoon

def group_vals(col):
    exp = group_table.loc[group_table["group"] == "expert", col].dropna()
    nov = group_table.loc[group_table["group"] == "novice", col].dropna()
    return exp, nov # twee Pandas-Series (lijst getallen + labels). daarna [0] = experts, [1]= novices


def mean_and_ci95(series):
    """Gemiddelde en halve breedte van de 95% CI (t, n-1). n<2 → geen balk."""
    x = np.asarray(series.dropna(), dtype=float)
    m = float(np.mean(x))
    if len(x) < 2:
        return m, 0.0
    sem = float(x.std(ddof=1) / np.sqrt(len(x)))
    half = float(student_t.ppf(0.975, len(x) - 1) * sem)
    return m, half

# n= aantal mensen op accuracy 
n_e = len(group_vals("acc")[0])
n_n = len(group_vals("acc")[1])
w = 0.36 #breedte van één staaf. Twee staven naast elkaar moeten smaller zijn dan 1, anders overlappen ze


def style_ax(ax): #een as (ax) heeft vier randen ("spines"). Boven en rechts uitzetten = minder kader
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# twee panelen
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={"width_ratios": [2.2, 1]}) # fig = het hele plaatje (titel, legende, opslaan) en awes = mijst van twee tekenvlakken: axes[0] links, axes[1] rechts

#linker paneel (acc)
acc_labels = ["FAM detection", "FAM move", "1-back"] #zelfde volgorde als Results: FAM, dan 1-back
acc_cols = ["fam_detection", "fam_move", "acc"]
x_acc = np.arange(len(acc_labels)) #Dit geeft de middens van de drie maten op de x-as

acc_exp = [mean_and_ci95(group_vals(c)[0]) for c in acc_cols]
acc_nov = [mean_and_ci95(group_vals(c)[1]) for c in acc_cols]
exp_x = x_acc - w / 2
nov_x = x_acc + w / 2

#bar: experts
axes[0].bar(
    exp_x,
    [m for m, _ in acc_exp],
    w,
    label=f"expert (n={n_e})",
    color=COLOR_EXPERT,
)
#bar: novices
axes[0].bar(
    nov_x,
    [m for m, _ in acc_nov],
    w,
    label=f"novice (n={n_n})",
    color=COLOR_NOVICE,
)
axes[0].errorbar(
    exp_x, [m for m, _ in acc_exp], yerr=[h for _, h in acc_exp],
    fmt="none", ecolor="black", capsize=3, elinewidth=1,
)
axes[0].errorbar(
    nov_x, [m for m, _ in acc_nov], yerr=[h for _, h in acc_nov],
    fmt="none", ecolor="black", capsize=3, elinewidth=1,
)
axes[0].axhline(0.5, color="#888888", ls="--", lw=0.9) # horizontale lijn bij kansniveau. FAM is geen zuivere 2AFC, maar 0.5 blijft een leesbaar anker zo
axes[0].set_xticks(x_acc) #zet de streepjes op 0,1,2 
axes[0].set_xticklabels(acc_labels) # zet onder de streeptjes de namen
axes[0].set_ylabel("Proportion correct")
ci_top = max(m + h for m, h in acc_exp + acc_nov)
axes[0].set_ylim(0, max(1.05, ci_top + 0.05))
axes[0].set_title("Accuracy")
style_ax(axes[0])

# rechter paneel (RT)
rt_exp, rt_nov = group_vals("rt_median") # mediane rt per persoon
m_e, h_e = mean_and_ci95(rt_exp)
m_n, h_n = mean_and_ci95(rt_nov)
axes[1].bar(-w / 2, m_e, w, color=COLOR_EXPERT) # het gemiddelde wordt genomen van die medianen
axes[1].bar(w / 2, m_n, w, color=COLOR_NOVICE)
axes[1].errorbar([-w / 2], [m_e], yerr=[h_e], fmt="none", ecolor="black", capsize=3, elinewidth=1)
axes[1].errorbar([w / 2], [m_n], yerr=[h_n], fmt="none", ecolor="black", capsize=3, elinewidth=1)
axes[1].set_xticks([0])
axes[1].set_xticklabels(["1-back"])
axes[1].set_ylabel("Median RT (s)")
axes[1].set_ylim(0, max(4.0, m_e + h_e, m_n + h_n) + 0.15)
axes[1].set_title("Reaction time")
style_ax(axes[1])

# legende, titel, opslaan
handles, labels_leg = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels_leg,
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    frameon=False,
)
fig.tight_layout()
out_png = OUT_DIR / "fig_group_means.png"
try:
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
except OSError:
    out_png = OUT_DIR / "fig_group_means_notitle.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print("origineel PNG open; schreef", out_png)
plt.close() #geheugen vrij, anders blijft de figuur in Python "open"


# Puntenfiguur
exp, nov = group_vals("acc") # acc per persoon (niet het groepsgemiddelde)
rng = np.random.default_rng(1) #1 is een seed
fig, ax = plt.subplots(figsize=(5.2, 4.2))
ax.scatter(rng.normal(0, 0.06, len(exp)), exp, c=COLOR_EXPERT, s=40, zorder=3)
ax.scatter(rng.normal(1, 0.06, len(nov)), nov, c=COLOR_NOVICE, s=40, zorder=3)
m_e, h_e = mean_and_ci95(exp)
m_n, h_n = mean_and_ci95(nov)
# groepsgemiddelde + 95% CI (geen staven; CI zit op het mean)
ax.errorbar(0, m_e, yerr=h_e, fmt="_", ms=18, color=COLOR_EXPERT, capsize=5, elinewidth=1.5, zorder=4)
ax.errorbar(1, m_n, yerr=h_n, fmt="_", ms=18, color=COLOR_NOVICE, capsize=5, elinewidth=1.5, zorder=4)
#Zelfde kanslijn, nu met woord 
ax.axhline(0.5, color="#888888", ls="--", lw=0.9)
ax.text(1.42, 0.5, "chance", va="center", ha="left", fontsize=8, color="#666666")

ax.set_xticks([0, 1])
ax.set_xticklabels(["expert", "novice"])
ax.set_ylabel("Proportion correct")
ax.set_xlim(-0.45, 1.45)
ax.set_ylim(0, max(1.05, m_e + h_e, m_n + h_n) + 0.04)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_title("1-back accuracy per participant")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_acc_points.png", dpi=300)
plt.close()
print("figures in", OUT_DIR) # print het pad, zodat je in de terminal ziet dat het gelukt is
