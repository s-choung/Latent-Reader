"""Download the KRAKEN v2 (MolSSI) DFT ligands with every conformer geometry and pack them (2026-12-16).

python fetch_kraken.py --work /workspace/kr/kraken_raw --out /workspace/kr/out/raw [--threads 10] [--limit 20]

API (checked 2026-12-16 from the OpenAPI document and sample responses):
  /molecules/umap?limit=N            -> [{molecule_id, umap1, umap2, pat, smiles}]   (1,611 DFT ligands)
  /molecules/{id}                    -> {molecule_id, smiles, molecular_weight, conformers_id[], compound_name}
  /conformers/export/xyz/{cid}       -> xyz text (count line, blank line, "El<TAB>x<TAB>y<TAB>z")
  /molecules/data/{id}?data_type=T   -> descriptors; valid T is probed here ("dft_data" answered "Invalid data type.")
The API gives no per-conformer energy (conformers/data/{cid} has data = null).

Written to --work (resumable, one file per molecule): info/<id>.json, xyz/<id>.xyz (all conformers, one frame each,
comment line "molecule_id=<id> conformer_id=<cid>").
Written to --out (this folder is uploaded): molecules.json, molecule_info.jsonl, kraken_xyz.tar.gz,
kraken_conformers.npz (key "m<id>|c<cid>", mol_id, conf_id, natoms, Z, pos, charge 0, mult 1),
descriptors_<T>.jsonl for every data type that answers, data_type_probe.json, fetch_summary.json.
"""
import argparse
import json
import os
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

B = "https://descriptor-libraries.molssi.org/api/kraken"
UA = {"User-Agent": "python-urllib (academic bulk download)"}
SYM = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
       "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
       "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()


def get(url, tries=6):
    err = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 422):
                raise
            err = e
        except Exception as e:  # timeouts, resets
            err = e
        time.sleep(min(60, 2 ** k))
    raise RuntimeError(f"{url}: {err}")


def parse_xyz(txt):
    """-> (symbols, positions). Accepts a bare xyz text or a JSON-quoted one."""
    if txt.lstrip().startswith('"'):
        txt = json.loads(txt)
    lines = txt.splitlines()
    n = int(lines[0].split()[0])
    rows = [ln.split() for ln in lines[2:2 + n]]
    if len(rows) != n or any(len(r) < 4 for r in rows):
        raise ValueError("xyz has fewer atom lines than its count")
    sym = [r[0].capitalize() for r in rows]
    for s in sym:
        if s not in SYM:
            raise ValueError(f"unknown element {s}")
    return sym, np.array([[float(v) for v in r[1:4]] for r in rows])


def one_molecule(mid, work):
    """Fetch info + every conformer of one molecule. Returns (mid, n_ok, n_fail)."""
    fi, fx = work / "info" / f"{mid}.json", work / "xyz" / f"{mid}.xyz"
    if fi.exists() and fx.exists():
        info = json.loads(fi.read_text())
        return mid, info["n_ok"], len(info["failed_conformers"])
    info = json.loads(get(f"{B}/molecules/{mid}"))
    frames, failed = [], []
    for cid in info.get("conformers_id") or []:
        try:
            sym, pos = parse_xyz(get(f"{B}/conformers/export/xyz/{cid}").decode())
            body = "\n".join(f"{s} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for s, p in zip(sym, pos))
            frames.append(f"{len(sym)}\nmolecule_id={mid} conformer_id={cid}\n{body}\n")
        except Exception as ex:
            failed.append([cid, f"{type(ex).__name__}: {ex}"[:200]])
    info["n_ok"], info["failed_conformers"] = len(frames), failed
    tmp = fx.with_suffix(".tmp")
    tmp.write_text("".join(frames))
    os.replace(tmp, fx)
    tmp = fi.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    os.replace(tmp, fi)
    return mid, len(frames), len(failed)


def read_frames(path):
    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        n = int(lines[i])
        tag = dict(kv.split("=") for kv in lines[i + 1].split())
        rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
        yield int(tag["conformer_id"]), [SYM.index(r[0]) for r in rows], [[float(v) for v in r[1:4]] for r in rows]
        i += 2 + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    (a.work / "info").mkdir(parents=True, exist_ok=True)
    (a.work / "xyz").mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def say(*x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)

    mols = json.loads(get(f"{B}/molecules/umap?limit=100000"))
    (a.out / "molecules.json").write_text(json.dumps(mols))
    ids = sorted(int(m["molecule_id"]) for m in mols)
    if a.limit:
        ids = ids[:a.limit]
    say("molecules listed:", len(mols), "fetching:", len(ids))

    n_ok = n_fail = done = 0
    mol_fail = []

    def safe(mid):
        try:
            return one_molecule(mid, a.work)
        except Exception as ex:
            return mid, -1, f"{type(ex).__name__}: {ex}"[:200]

    with ThreadPoolExecutor(a.threads) as pool:
        for mid, ok, fail in pool.map(safe, ids):
            done += 1
            if ok < 0:
                mol_fail.append([mid, fail])
            else:
                n_ok += ok
                n_fail += fail
            if done % 50 == 0 or done == len(ids):
                say(f"molecules {done}/{len(ids)} conformers ok={n_ok} failed={n_fail} mol_failed={len(mol_fail)} "
                    f"{time.time() - t0:.0f}s")

    # ---- descriptors: probe which data_type values answer, then fetch those for every molecule
    probe = {}
    for t in ("dft", "ml", "xtb", "xtb_ni", "dft_data", "ml_data", "xtb_data", "xtb_ni_data"):
        try:
            r = get(f"{B}/molecules/data/{ids[0]}?data_type={t}", tries=2).decode()
            probe[t] = "ok" if "Invalid" not in r[:200] else r[:200]
        except Exception as ex:
            probe[t] = f"{type(ex).__name__}: {ex}"[:200]
    (a.out / "data_type_probe.json").write_text(json.dumps(probe, indent=1))
    say("data_type probe:", probe)
    for t in [k for k, v in probe.items() if v == "ok"]:
        def desc(mid, t=t):
            try:
                return mid, json.loads(get(f"{B}/molecules/data/{mid}?data_type={t}", tries=3))
            except Exception as ex:
                return mid, {"error": f"{type(ex).__name__}: {ex}"[:200]}
        with ThreadPoolExecutor(a.threads) as pool, open(a.out / f"descriptors_{t}.jsonl", "w") as f:
            for mid, d in pool.map(desc, ids):
                f.write(json.dumps({"molecule_id": mid, "data": d}) + "\n")
        say("descriptors", t, "written", f"{time.time() - t0:.0f}s")

    # ---- pack
    keys, mol_id, conf_id, nat, Z, pos = [], [], [], [], [], []
    with open(a.out / "molecule_info.jsonl", "w") as f:
        for mid in ids:
            fi, fx = a.work / "info" / f"{mid}.json", a.work / "xyz" / f"{mid}.xyz"
            if not (fi.exists() and fx.exists()):
                continue
            f.write(fi.read_text() + "\n")
            for cid, z, p in read_frames(fx):
                keys.append(f"m{mid}|c{cid}")
                mol_id.append(mid)
                conf_id.append(cid)
                nat.append(len(z))
                Z.append(z)
                pos.append(p)
    np.savez_compressed(a.out / "kraken_conformers.npz", key=np.array(keys), mol_id=np.array(mol_id, np.int32),
                        conf_id=np.array(conf_id, np.int32), natoms=np.array(nat, np.int32),
                        Z=np.concatenate(Z).astype(np.int32), pos=np.concatenate(pos).astype(np.float64),
                        charge=np.zeros(len(keys), np.int32), mult=np.ones(len(keys), np.int32))
    with tarfile.open(a.out / "kraken_xyz.tar.gz", "w:gz") as tar:
        tar.add(a.work / "xyz", arcname="xyz")
    summary = {"molecules_listed": len(mols), "molecules_fetched": len(set(mol_id)), "conformers": len(keys),
               "atoms": int(sum(nat)), "conformer_failures": n_fail, "molecule_failures": mol_fail,
               "seconds": time.time() - t0, "api": B, "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (a.out / "fetch_summary.json").write_text(json.dumps(summary, indent=1))
    say("FETCH DONE", json.dumps({k: v for k, v in summary.items() if k != "molecule_failures"}))


if __name__ == "__main__":
    main()
