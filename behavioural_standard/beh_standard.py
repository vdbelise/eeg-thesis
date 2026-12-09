"""
Standaard gedragsanalyse (GEEN RSA).
====================================

Leervolgorde:
  0  paden + imports
  1  één subject inspecteren
  2  chess1back accuracy + RT
  3  FAM accuracy
  4  splitsen over visual / strategy / checkmate
  5  d-prime
  6  t-tests tussen groepen

Interpreter: eeg_thesis env.
"""
import pandas as pd #leest de tabel
from pathlib import Path
from scipy.stats import norm #norm.ppf is de z-waarde: kans → standaardnormaal (0.5 → 0, 0.84 → ~1)
from scipy.stats import ttest_ind #t-test tussen twee groepen; "verschilt het gemiddelde van de novices van de experts?"

# ---------------------------------------------------------------------------
# 0 — paden 
# ---------------------------------------------------------------------------
# EEG-BIDS in dit project

PTH_MAIN = Path(r"C:\Users\elise\eeg_thesis")
BIDS_ROOT = PTH_MAIN / "BIDS"  

SUBJECT = "sub-01"  # begin altijd met één persoon

# ---------------------------------------------------------------------------
# 1 
# ---------------------------------------------------------------------------
# Doel: één events-file (of alle runs van SUBJECT) in een DataFrame.
#
# EEG (dit project):
#   pad = BIDS_ROOT / SUBJECT / "eeg" / f"{SUBJECT}_task-chess1back_run-01_events.tsv"
#   sep="\t"
#   houd alleen rijen met trial_type == "stimulus"
#
# Print daarna:
#   df.columns
#   df[["stim_id", "check_status", "strategy_id", "visual_pair"]].head()
#   en ofwel preference, ofwel response_correct + response_time
#
# TYPE 1 HIER:
events_file = (
    BIDS_ROOT / SUBJECT / "eeg"
    / f"{SUBJECT}_task-chess1back_run-01_events.tsv"
)

print(events_file)
print(events_file.exists())

df = pd.read_csv(events_file, sep="\t") #sep="\t" omdat BIDS tabs gebruikt, geen komma's
stim = df[df["trial_type"] == "stimulus"].copy() #niet de extra rijen met info over fixatie, jitter en response. 

#print(len(df), "rijen in het bestand")
#print(len(stim), "stimulus-rijen")
#print(stim.columns.tolist())
#print(stim[["stim_id", "check_status", "strategy_id", "visual_pair"]].head())
#print(stim[["preference", "response_correct", "response_time"]].head())

# ---------------------------------------------------------------------------
# 2 — accuracy + RT 
# ---------------------------------------------------------------------------
# Accuracy-regel chess1back:
#   - skip eerste trial van elke run (geen vorig bord)
#   - skip als check_status van huidig == check_status van vorig  (geen juist antwoord)
#   - juist = deelnemer kiest het C-bord (via preference, of via response_correct)
#
# RT-regel:
#   - alleen trials met een antwoord
#   - per subject: mediaan, niet mean
#
# TYPE 2 HIER:
# stim is nu een mix van trials mét en zonder juist antwoord!
stim = stim.reset_index(drop=True) # behoudt de volgorde van de borden 

stim["prev_check"] = stim["check_status"].shift(1) # per rij het vorige bord nemen; rij 0 heeft geen vorig bord → moet weg
stim["is_transition"] = (
    stim["prev_check"].notna()
    & (stim["check_status"] != stim["prev_check"])
) # 2 v.w.: Er is een vorig bord (notna() sluit rij 0 uit) EN status wisselt van NC naar C of van C naar NC 

scored = stim[
    stim["is_transition"]
    & stim["response_correct"].isin(["yes", "no"]) # Is matbord gekozen?; n/a = geen antwoord of geen ground truth
].copy() #.copy() maakt een nieuwe tabel, zodat pandas later niet "klaagt"

n_correct = (scored["response_correct"] == "yes").sum()
n_scored = len(scored)
accuracy = n_correct / n_scored

stim["rt_s"] = pd.to_numeric(stim["response_time"], errors="coerce") # RT als getal lezen (n/a is nu een string); errors="coerce" zet n/a om naar ontbrekend, zodat .median() werkt
rt_median = stim["rt_s"].median() 

#print("n stimulus", len(stim))
#print("n C-NC transities met antwoord", n_scored)
#print("n juist", n_correct)
#print("accuracy", accuracy)
#print("mediane RT (s)", rt_median)
#print(stim["check_status"].value_counts())
#print(stim["is_transition"].value_counts())

# ---------------------------------------------------------------------------
# 2b - alle runs van DIT subject; zien ze mat in het algemeen
# ---------------------------------------------------------------------------
#TYPE 2b HIER:
eeg_dir = BIDS_ROOT / SUBJECT / "eeg"
event_files = sorted(eeg_dir.glob(f"{SUBJECT}_task-chess1back_run-*_events.tsv")) #.glob zoekt al de bestanden die op dat patroon lijken; sorted zet ze de runs per volgorde
print("n runs", len(event_files))

rows = [] 
for events_file in event_files: # elke ronde van de for is één run; events_file is het pad naar de TSV
    run = int(events_file.stem.split("run-")[1].split("_")[0]) # stem = bestandsnaam zonder .tsv; split("run-") knipt op run-; split("_")[0] pakt 03; int() maakt er het getal 3 van, zodat je latr kunt sorteren en rekenen. 
    df = pd.read_csv(events_file, sep="\t")
    stim = df[df["trial_type"] == "stimulus"].copy().reset_index(drop=True)
    stim["prev_check"] = stim["check_status"].shift(1)
    stim["is_transition"] = (
        stim["prev_check"].notna()
        & (stim["check_status"] != stim["prev_check"])
    )
    scored = stim[
        stim["is_transition"]
        & stim["response_correct"].isin(["yes", "no"])
    ]
    n_scored = len(scored)
    n_correct = (scored["response_correct"] == "yes").sum()
    n_transition = int(stim["is_transition"].sum())
    acc = n_correct / n_scored if n_scored else float("nan")
    resp_rate = n_scored / n_transition if n_transition else float("nan")
    rt = pd.to_numeric(stim["response_time"], errors="coerce").median()
    rows.append({
        "run": run,
        "n_stim": len(stim),
        "n_transition": n_transition,
        "n_scored": n_scored,
        "n_correct": n_correct,
        "resp_rate": resp_rate,
        "acc": acc,
        "rt_median": rt
    })

run_table = pd.DataFrame(rows) # maakt kolommen van de keys (run, n_stim,...)
print(run_table.to_string(index=False)) # .to_string(index=False) print de tabel zonder extra 0,1,2-kolom
print("totaal scored", run_table["n_scored"].sum())
print("totaal juist", run_table["n_correct"].sum())
print("response rate over runs", run_table["n_scored"].sum() / run_table["n_transition"].sum())
print("accuracy over runs", run_table["n_correct"].sum() / run_table["n_scored"].sum())


# ---------------------------------------------------------------------------
# LES 3 — FAM  (zie je een mat, typ de zet; zo niet, skip)
# ---------------------------------------------------------------------------
# Bestand: BIDS_ROOT / SUBJECT / "beh" / f"{SUBJECT}_task-familiarisation_beh.tsv"
# Kolommen: is_checkmate, responded, detection_correct, move_correct
#   - detection accuracy = mean(detection_correct) over 40 borden
#   - move accuracy     = mean(move_correct) over de 20 C-borden (n/a skippen)
#
# TYPE 3 HIER:
fam_file = BIDS_ROOT / SUBJECT / "beh" / f"{SUBJECT}_task-familiarisation_beh.tsv"
print(fam_file)
print(fam_file.exists())

fam = pd.read_csv(fam_file, sep="\t")
print(len(fam), "borden") # elke rij is één bord, dus len(fam) moet 40 zijn
print(fam.columns.tolist())
print(fam[["stim_id", "is_checkmate", "responded", "detection_correct", "move_correct"]].head()) # inspectie om te zien of de namen kloppen 

fam["detection_correct"] = pd.to_numeric(fam["detection_correct"], errors="coerce") # in TSV kunnen 0/1 of n/a als tekst staan. to.numeric maakt echte getallen; n/a wordt NaN. Daarna werken .mean() en .sum()
fam["move_correct"] = pd.to_numeric(fam["move_correct"], errors="coerce")
fam["is_checkmate"] = pd.to_numeric(fam["is_checkmate"], errors="coerce")
fam["responded"] = pd.to_numeric(fam["responded"], errors="coerce")

detection_acc = fam["detection_correct"].mean() # gemiddelde van 0/1 over alle rijen = fractie juiste "mat of niet?"-beslissing. Kans als iemand random typt/skipt ligt rond 0.5, maar de taak is geen zuivere 2AFC
n_c = (fam["is_checkmate"] == 1).sum() # aantal C-borden (20)
move_acc = fam.loc[fam["is_checkmate"] == 1, "move_correct"].mean() # .loc[voorwaarde, kolom] = alleen die rijen, alleen die kolom. 

print("n checkmate-borden", n_c)
print("n keer iest getypt", fam["responded"].sum())
print("detection accuracy", detection_acc) # zien of er een mat is, niet de zet. 
print("move accuracy (alleen C)", move_acc) # Het aantal juiste zetten op de 20 C-borden. Foute C-borden zijn: verkeerde/onvolledige zet of een miss. NC telt hier niet. 

# hits/misses/FA/CR
c = fam["is_checkmate"] == 1
r = fam["responded"] == 1
print("hits (C en getypt)", (c & r).sum())
print("misses (C en skip)", (c & ~r).sum())
print("false alarms (NC en getypt)", (~c & r).sum())
print("correct rejections (NC en skip)", (~c & ~r).sum()) 

# ---------------------------------------------------------------------------
# 4 - zien ze mat als het plaatje bijna hetzelfde is? 
# ---------------------------------------------------------------------------
# Gebruikt alle runs van sub-XX, maar zet de trials in één grote tabel.
# Daarna twee accuracy's: alle C-NC antwoorden en alleen de visual-pair-subset 
#
# TYPE 4 HIER:
all_stim = []
for events_file in event_files:
    run = int(events_file.stem.split("run-")[1].split("_")[0])
    df = pd.read_csv(events_file, sep="\t")
    stim = df[df["trial_type"] == "stimulus"].copy().reset_index(drop=True) #reset_index zodat shift het vorige bord is
    stim["run"] = run # onthoudt uit welke run de rij komt, na concat zou je dat anders kwijt zijn 
    stim["prev_check"] = stim["check_status"].shift(1)
    stim["prev_visual"] = stim["visual_pair"].shift(1) # visual pair is het tweeling-nummer (1-20): C-bord 15 en NC-bord 15 horen bij elkaar. 
    stim["is_transition"] = (
        stim["prev_check"].notna()
        & (stim["check_status"] != stim["prev_check"])
    )
    stim["same_visual"] = ( # same_visual is True als dit bord en het vorige bord datzelfde nummer hebben
        stim["prev_visual"].notna()
        & (stim["visual_pair"] == stim["prev_visual"])
    )
    stim["rt_s"] = pd.to_numeric(stim["response_time"], errors="coerce")
    all_stim.append(stim) #zet de hele run-tabel in all_stim

stim_all = pd.concat(all_stim, ignore_index=True) #alles onder elkaar zetten (10/12 tabellen onder elkaar;nieuwe rijnummers), dan scoren
scored = stim_all[
    stim_all["is_transition"]
    & stim_all["response_correct"].isin(["yes", "no"]) #alleen C-NC met antwoord
].copy()

scored["juist"] = scored["response_correct"] == "yes" #True telt als 1 

print("=== alle C-NC transities ===")
print("n", len(scored), "acc", scored["juist"].mean())

print("=== visual pair ===") # alleen de scored trials die ook tweelingen zijn. Zelfde acc formule, maar andere noemer: minder trials, maar visueel gecontroleerd. 
vis = scored[scored["same_visual"]]
print("n", len(vis))
print("acc", vis["juist"].mean() if len(vis) else float("nan")) # niet delen als die subset leeg is
print("rt median", vis["rt_s"].median()) # hoe snel op die twin-trials



# ---------------------------------------------------------------------------
# 5 — d-prime (hoe goed scheidt deze persoon C van NC?, ontdaan van "ze drukken altijd op dezelfde knop/typen altijd")
# ---------------------------------------------------------------------------
# 1-back (alleen C↔NC trials met antwoord):
#   hit = C gekozen
#   FA  = NC gekozen   
# 
# FAM detectie:
#   hit = responded==1 en is_checkmate==1
#   FA  = responded==1 en is_checkmate==0
#   d'  = z(H) - z(FA)
#
# TYPE LES 5 HIER:
def dprime_yesno(n_hit, n_miss, n_fa, n_cr):
    n_signal = n_hit + n_miss
    n_noise = n_fa + n_cr
    if n_signal == 0 or n_noise == 0:
        return float("nan"), float("nan"), float("nan")
    h = n_hit / n_signal
    f = n_fa / n_noise
    if h <= 0 or h >= 1 or f <= 0 or f >= 1:
        return float("nan"), h, f
    d = float(norm.ppf(h) - norm.ppf(f))
    return d, h, f 

# FAM: skip = "geen mat"
n_hit_fam = int((c & r).sum())
n_miss_fam = int((c & ~r).sum())
n_fa_fam = int((~c & r).sum())
n_cr_fam = int((~c & ~r).sum())
d_fam, h_fam, f_fam = dprime_yesno(n_hit_fam, n_miss_fam, n_fa_fam, n_cr_fam)

print("FAM hits/miss/FA/CR", n_hit_fam, n_miss_fam, n_fa_fam, n_cr_fam)
print("FAM H, FA", h_fam, f_fam)
print("FAM dprime", d_fam)

# 1-back: "ja" = huidige bord is beter
# juist + huidig C → koos C = current 
# juist + huidig NC → koos C = previous
chose_current = (
    ((scored["check_status"] == "C") & scored["juist"]) # ze drukten huidig beter als (C en juist) of (NC en fout)
     | ((scored["check_status"] == "NC") & ~scored["juist"])
)

is_C = scored["check_status"] == "C"
is_NC = scored["check_status"] == "NC"

n_hit_1b = int((chose_current & is_C).sum()) # current en huidig is mat
n_miss_1b = int((~chose_current & is_C).sum()) # previous, terwijl huidig mat is 
n_fa_1b = int((chose_current & is_NC).sum()) # current, terwijl huidig geen mat is 
n_cr_1b = int((~chose_current & is_NC).sum()) # previous, huidig is NC (goed)
d_1b, h_1b, f_1b = dprime_yesno(n_hit_1b, n_miss_1b, n_fa_1b, n_cr_1b)

print("1-back hits/miss/FA/CR", n_hit_1b, n_miss_1b, n_fa_1b, n_cr_1b )
print("1-back H, FA", h_1b, f_1b)
print("1-back dprime", d_1b)
# ---------------------------------------------------------------------------
# 6 — Welch t-test expert vs novice
# ---------------------------------------------------------------------------
# Eerst een tabel: één rij per subject (group, acc, rt, dprime, fam_acc)
# Dan scipy.stats.ttest_ind(..., equal_var=False)
# Cohen d ernaast.
#
# TYPE 6 HIER:
ppt = pd.read_csv(BIDS_ROOT / "participants.tsv", sep= "\t")
group_map = ppt.set_index("participant_id")["group"] # set_index.() maakt de rijnaam sub-01,sub-02,... en "group" neemt alleen die kolom

def scores_one(subject_id): #functie voor alle maten voor die ene persoon 
    eeg_dir = BIDS_ROOT / subject_id / "eeg"
    event_files = sorted(
        eeg_dir.glob(f"{subject_id}_task-chess1back_run-*_events.tsv") #alle events.tsv va de 1-back op run-nummer gesorteerd
    )
    if not event_files: #als de persoon geen files heeft, dan None (die persoon skippen en geen crash)
        return None

    all_stim = [] # alle runs samenvoegen
    for events_file in event_files:
        df = pd.read_csv(events_file, sep= "\t")
        stim = df[df["trial_type"] == "stimulus"].copy().reset_index(drop=True)
        stim["prev_check"] = stim["check_status"].shift(1)
        stim["is_transition"] = (
            stim["prev_check"].notna()
            & (stim["check_status"] != stim["prev_check"])
        )
        stim["rt_s"] = pd.to_numeric(stim["response_time"], errors="coerce")
        all_stim.append(stim) # .append: deze run-tabel in de lijst zetten

    stim_all = pd.concat(all_stim, ignore_index=True) # concat= alle runs onder elkaar, nieuwe rijnummers 0...N. Acc is daarna één getal per persoon, niet per run.
    scored = stim_all[
        stim_all["is_transition"]
        & stim_all["response_correct"].isin(["yes", "no"])
    ] # scored = wissels mét F/J (yes/no). Geen knop telt niet in accuracy. 
    n_scored = len(scored) # aantal antwoorden op transities
    n_correct = int((scored["response_correct"] == "yes").sum()) #daarvan yes
    acc = n_correct / n_scored if n_scored else float("nan") # juist / antwoorden; 0 antwoorden geeft nan (niet delen door 0)
    rt = stim_all["rt_s"].median() # mediaan RT over alle stimuli van die persoon 

    fam_file = (
        BIDS_ROOT / subject_id / "beh"
        / f"{subject_id}_task-familiarisation_beh.tsv"
    )
    fam_det = float("nan")
    fam_move = float("nan")
    if fam_file.exists():
        fam = pd.read_csv(fam_file, sep="\t")
        fam["detection_correct"] = pd.to_numeric(
            fam["detection_correct"], errors="coerce"
        )
        fam["move_correct"] = pd.to_numeric(
            fam["move_correct"], errors="coerce"
        )
        fam["is_checkmate"] = pd.to_numeric(
            fam["is_checkmate"], errors="coerce"
        )
        fam_det = fam["detection_correct"].mean() # gemiddelde detection_correct (mat of niet, 40 borden)
        fam_move = fam.loc[
            fam["is_checkmate"] == 1, "move_correct"
        ].mean() # gemiddelde move_correct alleen als is_checkmate == 1

    return { # één rij: dictionary; later één regel in de tabel: wie, groep, acc, RT, twee FAM-accs
        "subject": subject_id,
        "group": group_map.get(subject_id),
        "n_scored": n_scored,
        "acc": acc,
        "rt_median": rt,
        "fam_detection": fam_det,
        "fam_move": fam_move,
    }

subjects= sorted(p.name for p in BIDS_ROOT.glob("sub-*") if p.is_dir()) # iedereen: alle mappen sub-*. Voor elk scores_one
rows6 = []
for sid in subjects: 
    row = scores_one(sid)
    if row is not None: # None niet in de lijst
        rows6.append(row)

#lijst van dictionaries naar tabel. Print + telling expert/novice
group_table = pd.DataFrame(rows6)
print(group_table.to_string(index=False)) 
print("n expert", (group_table["group"] == "expert").sum())
print("n novice", (group_table["group"] == "novice").sum())

# demografie: zelfde mensen als in group_table (niet de hele participants.tsv)
demo = ppt[["participant_id", "age", "sex", "group", "rating"]].copy()
demo["age"] = pd.to_numeric(demo["age"], errors="coerce")
demo["rating"] = pd.to_numeric(demo["rating"], errors="coerce")  # ELO; novices zijn n/a → NaN
demo = demo[demo["participant_id"].isin(group_table["subject"])]


def mean_sd(series, digits=1):
    x = series.dropna()
    if len(x) == 0:
        return "n=0"
    if len(x) == 1:
        return f"n=1 M={x.mean():.{digits}f} SD=n/a"
    return f"n={len(x)} M={x.mean():.{digits}f} SD={x.std(ddof=1):.{digits}f}"


print("\n=== demografie per groep ===")
for g in ["expert", "novice"]:
    sub = demo[demo["group"] == g]
    n_f = int((sub["sex"] == "F").sum())
    n_m = int((sub["sex"] == "M").sum())
    print(f"\n{g} (n={len(sub)}; female n={n_f}, male n={n_m})")
    print("  age", mean_sd(sub["age"]))
    print("  ELO/rating", mean_sd(sub["rating"], digits=0))
    print("  age female", mean_sd(sub.loc[sub["sex"] == "F", "age"]))
    print("  age male", mean_sd(sub.loc[sub["sex"] == "M", "age"]))
    print("  ELO female", mean_sd(sub.loc[sub["sex"] == "F", "rating"], digits=0))
    print("  ELO male", mean_sd(sub.loc[sub["sex"] == "M", "rating"], digits=0))

# Welch per kolom
def welch_report(col):
    exp = group_table.loc[group_table["group"] == "expert", col].dropna()
    nov = group_table.loc[group_table["group"] == "novice", col].dropna()
    print(f"\n{col}: n experts={len(exp)} n novices={len(nov)}")
    if len(exp) < 2 or len(nov) < 2:
        print(" te weinig mensen voor Welch")
        return
    res = ttest_ind(exp, nov, equal_var=False)  # Welch: ongelijke varianties; df is decimaal (niet n1+n2-2)
    print(
        f" M_exp={exp.mean():.3f} M_nov={nov.mean():.3f} "
        f"t={res.statistic:.3f} df={res.df:.2f} p={res.pvalue:.4f}"
    )
for col in ["acc", "rt_median", "fam_detection", "fam_move"]:
    welch_report(col)

OUT_DIR = BIDS_ROOT / "derivatives" / "behavioural_standard"
OUT_DIR.mkdir(parents=True, exist_ok=True)
group_table.to_csv(OUT_DIR / "group_table.csv", index=False)
print("tabel", OUT_DIR / "group_table.csv")