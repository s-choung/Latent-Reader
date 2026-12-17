"""Energy + output node feature of one MLIP for many conformers, in one forward pass per structure (2026-12-16).

python embed_conf.py --model uma_s_1p1 --input kraken_conformers.npz --models-dir weights --runner runner.py \
                     --catalog models.json --out out/emb/uma_s_1p1 [--per-atom] [--block 2000] [--limit 20]

Model loading is 3_mlip_representation/setup/embed.py's (runner.build / runner.set_state, SHA-256 checked),
neutral singlet. The stored slot is the model's output node feature: the last module output whose name ends
with [node_embedding] (UMA, shape (n, 9, C): l = 0, 1, 2) or [node_feats] (MACE, (n, 19456)). If no such
output exists the last per-atom tensor of the forward pass is used and its name is written to meta.json.

Per block of structures one file shard_XXXX.npz (float16 features, nothing sliced: choose l-channels at analysis):
  key, mol_id, conf_id, natoms, energy_eV
  mean      (N, D)   mean over all atoms of the flattened node feature
  p_feat    (nP, D)  node feature of every P atom;  p_struct (row in this shard), p_atom (atom row in the structure)
  with --per-atom also: atom_feat (sum natoms, D), atom_Z, atom_off (N + 1)
A block whose shard file exists is skipped, so a killed run resumes. meta.json is rewritten after every block.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import time
import traceback
from pathlib import Path

import numpy as np

TARGET = re.compile(r"(\[node_embedding\]|\[node_feats\])$")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def torch_modules(obj, depth=0, seen=None, path="calc"):
    """Top-level torch.nn.Module objects reachable from the calculator (attribute walk, depth 5)."""
    import torch
    seen = set() if seen is None else seen
    found = []
    if id(obj) in seen or depth > 5:
        return found
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Module):
        return [(path, obj)]
    items = []
    if isinstance(obj, dict):
        items = list(obj.items())
    elif isinstance(obj, (list, tuple)):
        items = list(enumerate(obj))
    elif hasattr(obj, "__dict__") and not isinstance(obj, (str, bytes, np.ndarray)):
        items = list(vars(obj).items())
    for k, v in items:
        if isinstance(v, (str, bytes, int, float, bool, type(None), np.ndarray)):
            continue
        found += torch_modules(v, depth + 1, seen, f"{path}.{k}")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--runner", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-atom", action="store_true")
    ap.add_argument("--block", type=int, default=2000)
    ap.add_argument("--limit", type=int)
    # extra workers on the same --out: start at a later block and keep their own meta file (2026-12-16, one
    # process is CPU-bound at 0.34 s/structure, so several processes share the GPU and split the blocks)
    ap.add_argument("--start-block", type=int, default=0)
    ap.add_argument("--meta", default="meta.json")
    ap.add_argument("--end-block", type=int)          # exclusive; a second pod takes blocks [start, end)
    a = ap.parse_args()
    import torch
    from ase import Atoms

    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "log.txt", "a")

    def say(*x):
        s = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    os.environ["MODELS_DIR"] = str(a.models_dir.resolve())
    spec = importlib.util.spec_from_file_location("hb_runner", a.runner)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    cat = next(m for m in json.loads(a.catalog.read_text())["models"] if m["model_id"] == a.model)
    assert sha256(a.models_dir / cat["checkpoint"]) == cat["sha256"], "checkpoint hash mismatch"
    assert torch.cuda.is_available()
    calc = runner.build(a.model, "cuda", "omol")
    say("model", a.model, "torch", torch.__version__, "gpu", torch.cuda.get_device_name())

    state = {"n": -1, "hit": None, "last": None, "names": None}

    def keep(name, t):
        if isinstance(t, torch.Tensor) and t.dim() >= 2 and t.shape[0] == state["n"] and t[0].numel() >= 4 \
                and t.is_floating_point():
            if TARGET.search(name):
                state["hit"] = (name, t.detach())
            else:
                state["last"] = (name, t.detach())
            if state["names"] is not None:
                state["names"].append([name, list(t.shape)])

    def hook_for(name):
        def h(mod, inp, out):
            if isinstance(out, torch.Tensor):
                keep(name, out)
            elif isinstance(out, dict):
                for k, v in out.items():
                    keep(f"{name}[{k}]", v)
            elif isinstance(out, (tuple, list)):
                for i, v in enumerate(out):
                    keep(f"{name}[{i}]", v)
        return h

    n_hooks = 0
    for p, top in torch_modules(calc):
        if isinstance(top, torch.jit.ScriptModule):
            continue
        for name, mod in top.named_modules():
            if isinstance(mod, torch.jit.ScriptModule):
                continue
            mod.register_forward_hook(hook_for(f"{p}/{name}" if name else p))
            n_hooks += 1
    say("hooks registered:", n_hooks)

    d = np.load(a.input)
    keys, nat = d["key"], d["natoms"]
    off = np.r_[0, np.cumsum(nat)]
    n = len(keys) if a.limit is None else min(a.limit, len(keys))
    meta_path = a.out / a.meta
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "model": a.model, "checkpoint_sha256": cat["sha256"], "input": a.input.name, "per_atom": a.per_atom,
        "block": a.block, "slot": None, "slot_shape_per_atom": None, "failures": [], "seconds": 0.0, "n_ok": 0}
    t0 = time.time()

    for b0 in range(a.start_block * a.block, n if a.end_block is None else min(n, a.end_block * a.block), a.block):
        shard = a.out / f"shard_{b0 // a.block:04d}.npz"
        if shard.exists():
            continue
        rec = {k: [] for k in ("key", "mol_id", "conf_id", "natoms", "energy_eV", "mean", "p_feat", "p_struct",
                               "p_atom", "atom_feat", "atom_Z")}
        for i in range(b0, min(b0 + a.block, n)):
            s, e = off[i], off[i + 1]
            Z = d["Z"][s:e]
            at = Atoms(numbers=Z, positions=d["pos"][s:e])
            runner.set_state(a.model, at, 0, 1, "omol")
            state.update(n=int(e - s), hit=None, last=None, names=[] if meta["slot"] is None else None)
            try:
                calc.reset()
                at.calc = calc
                E = float(at.get_potential_energy())
                got = state["hit"] or state["last"]
                if got is None:
                    raise RuntimeError("no per-atom tensor captured")
                name, t = got
                if meta["slot"] is None:
                    meta["slot"], meta["slot_shape_per_atom"] = name, list(t.shape[1:])
                    meta["call_order_first_structure"] = state["names"]
                    say("slot:", name, list(t.shape), "target matched:", state["hit"] is not None)
                if name != meta["slot"] or list(t.shape[1:]) != meta["slot_shape_per_atom"]:
                    raise RuntimeError(f"slot changed: {name} {list(t.shape)}")
                feat = t.reshape(t.shape[0], -1).float()
                if not np.isfinite(E) or not bool(torch.isfinite(feat).all()):
                    raise RuntimeError("non-finite energy or feature")
                prow = np.flatnonzero(Z == 15)
                j = len(rec["key"])
                rec["key"].append(str(keys[i]))
                rec["mol_id"].append(int(d["mol_id"][i]))
                rec["conf_id"].append(int(d["conf_id"][i]))
                rec["natoms"].append(int(e - s))
                rec["energy_eV"].append(E)
                rec["mean"].append(feat.mean(0).cpu().numpy().astype(np.float16))
                if len(prow):
                    rec["p_feat"].append(feat[torch.as_tensor(prow, device=feat.device)].cpu().numpy().astype(np.float16))
                    rec["p_struct"] += [j] * len(prow)
                    rec["p_atom"] += prow.tolist()
                if a.per_atom:
                    rec["atom_feat"].append(feat.cpu().numpy().astype(np.float16))
                    rec["atom_Z"].append(Z.astype(np.int16))
            except Exception as ex:
                meta["failures"].append([str(keys[i]), f"{type(ex).__name__}: {ex}"[:300]])
                say(f"FAIL {keys[i]} {type(ex).__name__}: {ex}"[:300])
                if len(meta["failures"]) <= 3:
                    say(traceback.format_exc()[-1200:])
                if "out of memory" in str(ex).lower():
                    torch.cuda.empty_cache()
        if rec["key"]:
            D = rec["mean"][0].shape[0]
            arrs = dict(key=np.array(rec["key"]), mol_id=np.array(rec["mol_id"], np.int32),
                        conf_id=np.array(rec["conf_id"], np.int32), natoms=np.array(rec["natoms"], np.int32),
                        energy_eV=np.array(rec["energy_eV"], np.float64), mean=np.stack(rec["mean"]),
                        p_feat=np.concatenate(rec["p_feat"]) if rec["p_feat"] else np.zeros((0, D), np.float16),
                        p_struct=np.array(rec["p_struct"], np.int32), p_atom=np.array(rec["p_atom"], np.int32))
            if a.per_atom:
                arrs.update(atom_feat=np.concatenate(rec["atom_feat"]), atom_Z=np.concatenate(rec["atom_Z"]),
                            atom_off=np.r_[0, np.cumsum(rec["natoms"])].astype(np.int64))
            tmp = a.out / f"tmp_{b0 // a.block:04d}.npz"
            np.savez(tmp, **arrs)
            os.replace(tmp, shard)
            meta["n_ok"] += len(rec["key"])
        meta["seconds"] += time.time() - t0
        t0 = time.time()
        meta_path.write_text(json.dumps(meta, indent=1))
        done = min(b0 + a.block, n)
        say(f"block {b0 // a.block} done {done}/{n} ok_total={meta['n_ok']} fail_total={len(meta['failures'])} "
            f"elapsed={meta['seconds']:.0f}s rate={meta['seconds'] / max(meta['n_ok'], 1):.3f} s/structure")
    meta["complete"] = True
    meta_path.write_text(json.dumps(meta, indent=1))
    say("done", a.model, "ok", meta["n_ok"], "/", n, "failures", len(meta["failures"]))


if __name__ == "__main__":
    main()
