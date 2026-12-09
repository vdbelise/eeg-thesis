"""
Gedrags-RDM van ÉÉN persoon (nog geen groeps-pool, nog geen Pearson).
=============================================================================
Formule (Costantino et al. 2026): na counts i>j
  RDM(i,j) = |count(i>j) - count(j>i)| / [count(i>j) + count(j>i)]
  nooit vergeleken → 0; diagonaal → 0

Interpreter: eeg_thesis.
"""

# ---------------------------------------------------------------------------
# 0 — imports en paden
# ---------------------------------------------------------------------------
# Path, Agg, plt, np, pd
# PTH_MAIN, BIDS, SUBJECT = "sub-01"
# OUT zoals les 1
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import numpy as np 
import pandas as pd 

PTH_MAIN= Path(r"C:\Users\elise\eeg_thesis")
BIDS = PTH_MAIN / "BIDS"
SUBJECT = "sub-01"
OUT = PTH_MAIN / "BIDS" / "derivatives" / "behavioural_rsa"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1 — alle 1-back stimulus-rijen van deze persoon
# ---------------------------------------------------------------------------
# glob run-*_events.tsv, trial_type == stimulus
# kolommen: stim_id, preference
# vorig bord: stim_id.shift(1)  — eerste trial van een run heeft geen vorige
# houd rijen met preference in {current_preferred, previous_preferred}
# van 12 TSV's naar één tabel met "dit bord vs vorig bord"

# alle events-bestanden van deze persoon
eeg_dir = BIDS / SUBJECT / "eeg"
event_files = sorted(
    eeg_dir.glob(f"{SUBJECT}_task-chess1back_run-*_events.tsv")
)
print("n runs", len(event_files))

# per run: alleen borden, daarna "vorig bord"
all_stim = [] # lege python-lijst. elke ronde van de for is één run. 
for events_file in event_files:
    run = int(events_file.stem.split("run-")[1].split("_")[0]) # stem = bestandsnaam zonder .tsv; split("run-") knipt op run; split("_") pakt 03 en int() maakt er 3 van om later te kunnen rekenen
    df = pd.read_csv(events_file, sep="\t") # BIDS-events zijn tab-gescheiden
    stim = df[df["trial_type"] == "stimulus"].copy().reset_index(drop=True) # alleen stimulus rijen nemen, geen fixation/response/jitter/run_start/... 

    stim["run"] = run # elke rij onthoudt uit welke run hij komt. Na concat zou je dat anders kwijt zijn. 
    stim["stim_id"] = pd.to_numeric(stim["stim_id"], errors="coerce") # stim_id moet een getal zijn (1..40). Tekst of n/a wordt NaN. Zonder dit faalt int(row.stim_id) in blok 2. 
    stim["prev_id"] = stim["stim_id"].shift(1) # shift(1) schuift de kolom één rij omlaag

    all_stim.append(stim) # zet de hele run-tabel in de lijst (nog niet onder elkaar)

# alles onder elkaar, dan alleen echte keuzes
stim_all = pd.concat(all_stim, ignore_index=True) # concat( , ignore_index=True): 12 tabellen onder elkaar, nieuwe rijnummers 0...N

# kolom preference op de huidige stimulus-rij
ok = stim_all["preference"].isin(["current_preferred", "previous_preferred"]) # isin([...]) geeft per rij True/False
pairs = stim_all[ok & stim_all["prev_id"].notna()].copy() # prev_id.notna() = "er is een vorig bord" (vagnet voor rij 0 van elke run); & = beide waar; pairs = alleen duels die in de RDM mogen

print("n stimulus-rijen", len(stim_all)) # alle getoonde borden
print("n vergelijking (preference + vorig bord)", len(pairs)) # is kleiner dan len(stim_all)
print(pairs[["run", "stim_id", "prev_id", "preference"]].head()) # toont de eerste 5 duels

# ---------------------------------------------------------------------------
# 2 — counts + RDM-formule
# ---------------------------------------------------------------------------
# count[winner, loser] += 1   (index = stim_id - 1, want Python 0…39)
# daarna voor elk i,j (i!=j): formule; i==j: 0
# print: n comparisons, shape, diag 0, symmetric, hoeveel cellen > 0
# tellen, dan formule: count - gehele getallen (hoe vaak wint bord A van bord B); rdm - floats 0...1: Andrea's cel

# Tellen
n_stim = 40 
count = np.zeros((n_stim, n_stim), dtype=int) # leeg raster, allemaal 0. dtype=int omdat ik +=1 doe

for row in pairs.itertuples(index=False): 
    cur = int(row.stim_id) -1 # borden in de CSV/TSV zijn 1..40. Python-rijen zijn 0..39. Dus -1. Cel [0, 1] = bord 1 vs bord 2 
    prv = int(row.prev_id) -1
    if row.preference == "current_preferred":
        count[cur, prv] +=1
    else: 
        count[prv, cur] +=1

# Formule
rdm = np.zeros((n_stim, n_stim), dtype=float) # lege rdm begint op 0.0. 
for i in range(n_stim): # dubbele lus: elke cel (i, j)
    for j in range(n_stim):
        if i == j: # hetzelfde bord; diagonaal blijft 0
            continue # sla deze cel over, laat 0 staan
        n = count[i, j] + count[j, i] # noemer = alle keren dat het paar voorkwam (A won of B won)
        if n == 0: # dit subject heeft dit paar nooit vergeleken; cel blijft 0 
            continue
        rdm[i, j] = abs(count[i, j] - count[j, i]) / n # teller = hoe oneven de uitslag was. Delen door n ->0...1 (altijd dezelfde winaar = 1 en gelijk/geen consistente voorkeur = 0); abs maakt (i, j) gelijk aan (j, i) -> daarom is de rdm symmetrisch en count niet

print("n comparisons", int(count.sum())) # som van alle tellingen (= len(pairs))
print("shape", rdm.shape)
print("diag 0", np.allclose(np.diag(rdm), 0))
print("symmetric", np.allclose(rdm, rdm.T)) # rdm.T = spiegel
print("n cells > 0:", int((rdm > 0).sum())) # hoeveel cellen echt een voorkeur tonen. Moet een even getal zijn, want beide driehoeken. Veel cellen 0 is normaal: één persoon ziet niet elk van de 780 paren. 

# ---------------------------------------------------------------------------
# 3 — één heatmap (Engels)
# ---------------------------------------------------------------------------
# imshow 0–1, titel Behavioural RDM (sub-01)
# save fig_beh_rdm_sub-01.png
fig, ax = plt.subplots(figsize=(5.5, 4.5)) # plt.subplots maakt het canvas (fig) en één assenstelsel (ax); figsize=(breedte, hoogte)
im = ax.imshow(rdm, cmap="YlGnBu", vmin=0, vmax=1, origin="upper") #imshow kleurt elke cel 
ax.set_title("Behavioural RDM (sub-01)")
ax.set_xlabel("board")
ax.set_ylabel("board")
ax.set_xticks([0, 19, 39]) # zijn Python-indexen
ax.set_yticks([0, 19, 39])
ax.set_xticklabels(["1", "20", "40"]) # labels zijn bordnummers 
ax.set_yticklabels(["1", "20", "40"])
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="dissimilarity")
fig.tight_layout()

out_png = OUT / "fig_beh_rdm_sub-01.png"
fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
plt.close() # sluit het figuur in het geheugen (Agg toont het toch niet)
print("saved", out_png)

