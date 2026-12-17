# Latent-Reader

Read the atomic latent features of a pretrained machine learning interatomic potential (MLIP) for many molecular
structures, and store them per structure.

The scripts were used to embed every conformer of the Kraken phosphine ligand library with UMA-S-1.1 and
MACE-OMOL-0. The resulting data are on Hugging Face:
[Seanmonami/mlip-embedding-kraken](https://huggingface.co/datasets/Seanmonami/mlip-embedding-kraken).

![Storage scheme](docs/scheme_mlip.png)

A structure goes through a pretrained MLIP once. The output node feature of every atom is taken, and two forms
are stored: the feature of each P atom and the mean over all atoms. With `--per-atom` the feature of every atom is
stored as well.

## What is stored

One file `shard_XXXX.npz` per block of structures, features as float16.

| Array | Shape | Content |
|---|---|---|
| `key`, `mol_id`, `conf_id` | (N,) | Structure identifiers |
| `natoms`, `energy_eV` | (N,) | Atom count and model energy |
| `mean` | (N, D) | Mean of the node feature over all atoms |
| `p_feat` | (nP, D) | Node feature of every P atom |
| `p_struct`, `p_atom` | (nP,) | Row of the structure in the shard, row of the atom in the structure |

D is 1,152 for UMA-S-1.1 (9 x 128) and 19,456 for MACE-OMOL-0. Nothing is sliced at extraction: the L = 0, 1 and 2
components are all kept, and the analysis chooses which ones to use.

![L components](docs/scheme_L.png)

Only the L = 0 component is invariant to rotation. The mean over atoms of the L = 1 and L = 2 components depends on
the orientation of the structure.

Positions of the L = 0 component:

- UMA-S-1.1: the first 128 of the 1,152 values (the feature has shape 9 x 128, and the first row is L = 0).
- MACE-OMOL-0: columns 0 to 1,023, 9,216 to 10,239 and 18,432 to 19,455 (one block of 1,024 per layer).

## Usage

```sh
# 1. checkpoints (SHA-256 checked; gated models need `hf auth login`)
python download.py --models uma_s_1p1 mace_omol_0 --dest weights

# 2. Kraken conformers from the MolSSI descriptor library
python fetch_kraken.py --work work --out raw

# 3. features of one model for every conformer
python embed_conf.py --model mace_omol_0 --input raw/kraken_conformers.npz --models-dir weights \
    --runner runner.py --catalog models.json --out out/mace_omol_0 --block 500

# 4. lowest-energy conformer of every ligand, from the model energies
python select_lowest.py --emb out/uma_s_1p1 --input raw/kraken_conformers.npz --out out/lowest_uma.json
```

`embed_conf.py` skips a block whose shard file exists, so a stopped run resumes. `--start-block` and `--end-block`
split one run over several machines. Structures are treated as neutral singlets.

Each model needs its own Python environment (fairchem-core for UMA, mace-torch for MACE). `models.json` lists the
checkpoints with their source, licence and hash.

## Kraken run

![Kraken ligands](docs/scheme_pat.png)

| Item | Value |
|---|---|
| Ligands with conformers | 1,604 |
| Conformers | 33,489 |
| UMA-S-1.1 | 34 shards of 1,000 conformers |
| MACE-OMOL-0 | 67 shards of 500 conformers, in the folders `emb`, `emb_x` and `emb_y` (merge by shard number) |

## Files

| File | Role |
|---|---|
| `embed_conf.py` | Energy and node features for many structures, one forward pass each |
| `runner.py` | Builds the calculator of each model |
| `models.json` | Checkpoint catalogue |
| `download.py` | Downloads and verifies checkpoints |
| `fetch_kraken.py` | Downloads the Kraken ligands and conformer geometries |
| `select_lowest.py` | Picks the lowest-energy conformer per ligand |

## References

- Kraken: T. Gensch et al., J. Am. Chem. Soc. 2022, 144, 1205-1217.
- Kraken and the descriptor libraries are hosted by MolSSI at https://descriptor-libraries.molssi.org.

The model weights and the Kraken data keep the licences of their authors.
