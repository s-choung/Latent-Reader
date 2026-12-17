"""Pick the lowest-energy conformer of every ligand from one model's shard energies (2026-12-16).

python select_lowest.py --emb out/emb/uma_s_1p1 --input out/raw/kraken_conformers.npz --out out/lowest

The KRAKEN API gives no conformer energies, so the choice is made with the MLIP energy of --emb's model.
Writes kraken_lowest.npz (same fields as the input, one structure per ligand) and lowest.csv
(mol_id, conf_id, key, n_conf_computed, n_conf_listed, e_min_eV, e_range_eV).
A ligand is still listed when only part of its conformers were computed; compare the two n_conf columns.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--emb", type=Path, required=True)
ap.add_argument("--input", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

E = {}
for f in sorted(a.emb.glob("shard_*.npz")):
    s = np.load(f)
    E.update(zip(s["key"].tolist(), s["energy_eV"].tolist()))
d = np.load(a.input)
keys, mol = d["key"].tolist(), d["mol_id"]
off = np.r_[0, np.cumsum(d["natoms"])]
by = {}
for i, k in enumerate(keys):
    by.setdefault(int(mol[i]), []).append(i)
pick, rows = [], []
for m in sorted(by):
    have = [(E[keys[i]], i) for i in by[m] if keys[i] in E]
    if not have:
        continue
    e, i = min(have)
    pick.append(i)
    rows.append([m, int(d["conf_id"][i]), keys[i], len(have), len(by[m]), e, max(x[0] for x in have) - e])
pick = np.array(pick)
np.savez_compressed(a.out / "kraken_lowest.npz", key=d["key"][pick], mol_id=d["mol_id"][pick],
                    conf_id=d["conf_id"][pick], natoms=d["natoms"][pick],
                    Z=np.concatenate([d["Z"][off[i]:off[i + 1]] for i in pick]),
                    pos=np.concatenate([d["pos"][off[i]:off[i + 1]] for i in pick]),
                    charge=d["charge"][pick], mult=d["mult"][pick])
with open(a.out / "lowest.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mol_id", "conf_id", "key", "n_conf_computed", "n_conf_listed", "e_min_eV", "e_range_eV"])
    w.writerows(rows)
print("ligands with a lowest conformer:", len(rows), "of", len(by),
      "| ligands with all conformers computed:", sum(r[3] == r[4] for r in rows), flush=True)
