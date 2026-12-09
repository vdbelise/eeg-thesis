"""
Combining stimuli for Appendix
=================================
0: imports + paths
1: Loading one board (test)
2: 4x5 grid

Interpreter: eeg_thesis env. 
"""
# ---------------------------------------------------------------------------
# 0 — imports + paden
# ---------------------------------------------------------------------------
from pathlib import Path
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg 
import pandas as pd

ROOT = Path(r"C:\Users\elise\eeg_thesis")
CSV = ROOT / "BIDS" / "stimuli" / "stimuli.csv"
IMG = ROOT / "BIDS" / "stimuli" / "images"
OUT = ROOT / "Thesis" / "Writing" / "Appendix"
OUT.mkdir(parents=True, exist_ok=True) #mkdir maakt een map als die nog niet bestaat

stim = pd.read_csv(CSV)
print(stim[["trigger_id", "filename", "check_status"]].head()) #binnenste [] = lijst met drie kolomnamen; buitenste [] = geef me die kolommen uit de tabel
print("n board:", len(stim))
print("images folder exists?", IMG.exists())
print("n png:", len(list(IMG.glob("*.png"))))

# ---------------------------------------------------------------------------
# 1 — één bord laden
# ---------------------------------------------------------------------------
c_boards = stim[stim["check_status"] == "C"].reset_index(drop=True)
nc_boards = stim[stim["check_status"] == "NC"].reset_index(drop=True)
print("n C:", len(c_boards), "n NC:", len(nc_boards))

row = c_boards.iloc[0] #iloc[O] = de eerste van die matborden
path = IMG / row["filename"]
print("first checkmate:", row["trigger_id"], path.name, "exists?", path.exists())

img = mpimg.imread(path) # imread = pixels inladen
print("shape:", img.shape) #shape is meestal hoogte x breedte x 3 

fig, ax = plt.subplots()
ax.imshow(img)
ax.axis("off")
ax.set_title(str(int(row["trigger_id"])))
fig.savefig(OUT / "test_one_board.png", dpi=150, bbox_inches="tight")
plt.close()
print("saved", OUT / "test_one_board.png")

# ---------------------------------------------------------------------------
# 2 — 4x5 grid
# ---------------------------------------------------------------------------
def save_grid(boards, outfile): 
    nrows, ncols = 4, 5
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 10))
    for i, ax in enumerate(axes.flat):
        if i >= len(boards):
            ax.axis("off")
            continue
        row = boards.iloc[i]
        img = mpimg.imread(IMG / row["filename"])
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(str(int(row["trigger_id"])), fontsize=9)
    fig.tight_layout()
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close()
    print("saved", outfile)

save_grid(c_boards, OUT / "fig_appendix_checkmate.png")
save_grid(nc_boards, OUT / "fig_appendix_noncheckmate.png")