"""
Drie MODEL-RDMs.
=================================================
Doel: 40×40 uit stimuli.csv
  checkmate  ← check_status  (C vs NC)
  visual     ← visual_pair
  strategy   ← strategy_id

0 = zelfde label, 1 = ander label, diagonaal = 0.

Interpreter: eeg_thesis.
"""

# ---------------------------------------------------------------------------
# 0 — imports en paden
# ---------------------------------------------------------------------------
# Path, matplotlib Agg, pyplot, numpy, pandas
# PTH_MAIN, CSV (BIDS/stimuli/stimuli.csv), OUT (BIDS/derivatives/behavioural_rsa)
# OUT.mkdir
from pathlib import Path #Paden als objecten. Daarna mag je / gebruiken ipv \\.

import matplotlib
matplotlib.use("Agg") #PNG schrijven zonder venster, moet voor pyplot staan!
import matplotlib.pyplot as plt #heatmaps, savefig
import numpy as np #Later de 40x40 array 
import pandas as pd #Leest de tabel (CSV, kolommen, rijen)

PTH_MAIN = Path(r"C:\Users\elise\eeg_thesis")
CSV = PTH_MAIN / "BIDS" / "stimuli" / "stimuli.csv" #dit is de enige databron die nodig is voor dit script
OUT = PTH_MAIN / "BIDS" / "derivatives" / "behavioural_rsa"
OUT.mkdir(parents=True, exist_ok=True) #maak de map als die er nog niet is. exist_ok = geen crash als hij er al is; parents=True = ook tussenliggende mappen 

# ---------------------------------------------------------------------------
# 1 — CSV en labels
# ---------------------------------------------------------------------------
# read_csv, sort trigger_id, reset_index
# print head van trigger_id, check_status, visual_pair, strategy_id
# print n boards (40)
# labels_check, labels_visual, labels_strategy  (.to_numpy)
stim = pd.read_csv(CSV)
stim = stim.sort_values("trigger_id").reset_index(drop=True) #leest de 40 stellingen. Elke rij is één bord. 
print(stim[["trigger_id", "check_status", "visual_pair", "strategy_id"]].head()) #je krijgt een lijst van kolomnamen; buitenste [] = geef me deze selectie uit de tabel en binnenste [] = dit zijn vier kolomnamen
print("n boards:", len(stim))

labels_check = stim["check_status"].to_numpy() #één kolom (Series): "C" of "NC" en die kolom als NumPy-rij van lengte 40, klaar voor labels[i] == labels[j] in blok 2
labels_visual = stim["visual_pair"].to_numpy()
labels_strategy = stim["strategy_id"].to_numpy()


# ---------------------------------------------------------------------------
# 2 — binary_rdm + drie matrices + controles
# ---------------------------------------------------------------------------
# def binary_rdm(labels):  lus i, j  → 0 of 1, diagonaal 0
# rdm_check, rdm_visual, rdm_strategy
# print shape, unique pairs (n*(n-1)//2), diag 0?, symmetric?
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

n = rdm_check.shape[0] #check op slechts 1 RDM want als één matrix 40x40 is en symmetrisch, zijn de andere dat wss ook
print("shape:", rdm_check.shape)
print("unique pairs:", n * (n - 1) // 2) # // staat voor gehele deling 
print("diag 0?", np.allclose(np.diag(rdm_check), 0)) # de 40 diagonaalcellen meoten 0 zijn
print("symmetric?", np.allclose(rdm_check, rdm_check.T)) #rdm.T = spiegel; bij een RDM is (i,j) = (j,i); allclose(a,b) = "alle cellen nagenoeg gelijk"
# ---------------------------------------------------------------------------
# 3 — drie heatmaps (Engelse titels)
# ---------------------------------------------------------------------------
# subplots 1×3, imshow vmin=0 vmax=1
# ticks bord 1 / 20 / 40
# colorbar, save fig_model_rdms_les1.png, plt.close
fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0))
panels = [
  (rdm_check, "Checkmate model RDM"),
  (rdm_visual, "Visual model RDM"),
  (rdm_strategy, "Strategy model RDM")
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
fig.suptitle("Theoretical RDMs (0 = same label, 1 = different)", fontsize=12)
out_png = OUT / "fig_model_rdms.png"
fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print("saved", out_png)
