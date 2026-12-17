"""metalcomp_bench 단일점 — OMol25 val 금속착물, 13 모델.

  python runner.py --model uma_s_1p1 --input data/shard0of8.npz [--limit 5] [--device cuda]
  python runner.py --model uma_s_1p1 --task oc20 --input data/neutral_singlet.npz   # UMA 의 다른 task

결과: results/<입력 이름>/<모델>/results.csv  + forces/part_XXXXX.npz (예측 힘, float32)
CSV 행과 힘은 CHUNK 구조마다 함께 쓴다 -> 중간에 죽어도 CSV 에 있는 ok 행은 힘도 있다.
재실행하면 ok 행은 건너뛰고 나머지만 다시 계산한다 (재시도 행은 CSV 에 덧붙는다).
전하·다중도(2S+1)는 입력 npz 의 charge/mult 를 모델마다 맞는 방식으로 넘긴다.
체크포인트는 metalcomp_bench/models 를 쓴다 (MODELS_DIR 로 바꿀 수 있다).
--task 는 fairchem 모델만. omol 이외 task 는 학습 때처럼 charge=0, spin=0 을 넣고 결과는 <모델>_<task>/ 에 쓴다.
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get('MODELS_DIR', HERE.parent / 'models'))
CHUNK = 500

# 이름: (env, 체크포인트(MODELS_DIR 기준), 종류)
MODELS = {
    'uma_s_1p1':          ('fairchem', 'UMA/uma-s-1p1.pt', 'fairchem'),
    'uma_m_1p1':          ('fairchem', 'UMA/uma-m-1p1.pt', 'fairchem'),
    'uma_s_1p2':          ('fairchem', 'UMA/uma-s-1p2.pt', 'fairchem'),   # OMol-1 학습, fairchem>2.16
    'esen_sm_conserving': ('fairchem', 'eSEN/esen_sm_conserving_all.pt', 'fairchem'),
    'esen_sm_direct':     ('fairchem', 'eSEN/esen_sm_direct_all.pt', 'fairchem'),
    'esen_md_direct':     ('fairchem', 'eSEN/esen_md_direct_all.pt', 'fairchem'),
    'mace_omol_0':        ('mace', 'MACE/MACE-omol-0-extra-large-1024.model', 'mace_omol'),
    'mace_polar_1_m':     ('mace', 'MACE/MACE-POLAR-1-M.model', 'mace_polar'),
    'mace_polar_1_l':     ('mace', 'MACE/MACE-POLAR-1-L.model', 'mace_polar'),
    'orbmol_v2':          ('orb', 'Orb/orbmol-v2-teqabfhg-20260523.ckpt', 'orbmol-v2'),
    'orb_v3_cons_omol':   ('orb', 'Orb/orb-v3-conservative-omol-20250820.ckpt', 'orb-v3-conservative-omol'),
    'orb_v3_direct_omol': ('orb', 'Orb/orb-v3-direct-omol-20250820.ckpt', 'orb-v3-direct-omol'),
    'dpa4_plus':          ('dp', 'DPA/DPA4-Plus-OMol25-100M-v20260820.pt', 'dp'),
    'dpa4_pro_paper':     ('dp', 'DPA/DPA4-Pro-OMol25.pt', 'dp'),
    # 'Other models' (2026-10-23, data/rand500.npz 만). AllScAIP = facebook/OMol25 gated, fairchem>=2.20
    'allscaip_md_direct': ('fairchem', 'AllScAIP/AllScAIP-OMol102M-md-d.pt', 'fairchem'),
    'allscaip_md_cons':   ('fairchem', 'AllScAIP/AllScAIP-OMol102M-md-cons.pt', 'fairchem'),
    # SevenNet-Omni omol25_low head (wB97M-V). 전하·다중도 입력 없음
    'sevennet_omni':      ('sevenn', 'SevenNet/checkpoint_sevennet_omni.pth', 'omol25_low'),
    'sevennet_omni_i8':   ('sevenn', 'SevenNet/checkpoint_sevennet_omni_i8.pth', 'omol25_low'),
    'sevennet_omni_i12':  ('sevenn', 'SevenNet/checkpoint_sevennet_omni_i12.pth', 'omol25_low'),
    # '2. Models' 에서 val 을 안 돌린 모델 (2026-10-23, data/rand500.npz 만)
    'uma_s_1p2p1':        ('fairchem', 'UMA/uma-s-1p2p1.pt', 'fairchem'),
    'mace_polar_1_s':     ('mace', 'MACE/MACE-POLAR-1-S.model', 'mace_polar'),
    'mace_omol_0_4m':     ('mace', 'MACE/MACE-omol-0-extra-large-4M.model', 'mace_omol'),
    'mace_mh_1_omol':     ('mace', 'MACE/mace-mh-1.model', 'mace_mh'),            # omol head, 전하·다중도 입력 없음
    'dpa3_omol_large':    ('dp313', 'DPA/DPA3-Omol-Large.pt', (None, 'fparam')),  # 3.2.0 GPU 버그 -> deepmd 3.1.3
    'dpa4_beta_omol':     ('dp', 'DPA/DPA4-Beta.pt', ('OMol25', 'charge_spin')),
    'dpa33_1m_omol':      ('dp', 'DPA/DPA-3.3-1M.pt', ('OMol25', 'charge_spin')),
    'dpa32_5m_omol':      ('dp', 'DPA/DPA-3.2-5M.pt', ('OMol25', 'fparam')),
}
# DPA4 / DPA4C 크기별 (deepmodelingcommunity/DPA4-OMol, DPA4C-OMol). DPA4-Plus 는 위에서 val 전체 완료
for _fam in ('DPA4', 'DPA4C'):
    for _size in ('Nano', 'Mini', 'Neo', 'Air', 'Plus'):
        if (_fam, _size) != ('DPA4', 'Plus'):
            MODELS[f'{_fam.lower()}_{_size.lower()}'] = ('dp', f'DPA/{_fam}-{_size}-OMol25-100M-v20260820.pt', 'dp')
FIELDS = ['key', 'natoms', 'charge', 'mult', 'model', 'status', 'energy_eV', 'e_ref_eV', 'e_err_eV',
          'fmax_eV_per_A', 'f_mae_eV_per_A', 'f_rmse_eV_per_A', 'seconds', 'error']


def build(name, device, task='omol'):
    env, rel, kind = MODELS[name]
    path = str(MODELS_DIR / rel)
    if kind == 'fairchem':
        # get_predict_unit 과 같은 로더. 원자 참조(atom_refs)는 원자 1개 계에만 쓰이므로 넘기지 않는다
        # (금속착물은 전부 다원자). 이전 get_predict_unit 결과와 같은지는 check.npz 로 확인한다.
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.units.mlip_unit import load_predict_unit
        return FAIRChemCalculator(load_predict_unit(path, 'batch', device=device), task_name=task)
    if kind == 'mace_omol':
        from mace.calculators import mace_omol
        return mace_omol(model=path, device=device, default_dtype='float64')
    if kind == 'mace_polar':
        from mace.calculators import mace_polar
        calc = mace_polar(model=path, device=device, default_dtype='float64')
        # 외부 전기장 0, 좌표를 원점으로 옮겨 계산 (먼 절대좌표에서 장거리 항 OOM; 평행이동 불변 확인됨)
        calculate = calc.calculate

        def calc_centered(atoms=None, *a, **kw):
            atoms.info.setdefault('external_field', [0.0, 0.0, 0.0])
            orig = atoms.positions.copy()
            atoms.positions = orig - orig.mean(axis=0)
            try:
                return calculate(atoms, *a, **kw)
            finally:
                atoms.positions = orig
                if getattr(calc, 'atoms', None) is not None:
                    calc.atoms.positions = orig.copy()
        calc.calculate = calc_centered
        return calc
    if env == 'orb':
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator
        model, adapter = pretrained.ORB_PRETRAINED_MODELS[kind](weights_path=path, device=device,
                                                                precision='float32-highest')
        return ORBCalculator(model, atoms_adapter=adapter, device=device)
    if kind == 'mace_mh':
        from mace.calculators import mace_mp
        return mace_mp(model=path, device=device, default_dtype='float64', head='omol')
    if env in ('dp', 'dp313'):
        from deepmd.calculator import DP
        if isinstance(kind, tuple):
            # OpenLAM DPA3 계열 TorchScript: 프로파일링 실행기가 입력 모양마다 재최적화해 구조당 15~27 s
            # -> 끈다 (tmqm_rh_newmlip/RUN/models.py 와 같음, 에너지 1e-6 eV 까지 동일)
            import torch
            torch._C._jit_set_profiling_executor(False); torch._C._jit_set_profiling_mode(False)
            return DP(model=path, head=kind[0]) if kind[0] else DP(model=path)
        return DP(model=path)
    if env == 'sevenn':
        from sevenn.calculator import SevenNetCalculator
        return SevenNetCalculator(model=path, modal=kind, device=device)
    raise ValueError(name)


def set_state(name, atoms, charge, mult, task='omol'):
    if task != 'omol':
        charge, mult = 0, 0
    atoms.info.update(charge=int(charge), spin=int(mult))       # fairchem / MACE / Orb
    if MODELS[name][0] in ('dp', 'dp313'):
        kind = MODELS[name][2]
        # fparam 모델(DPA3-Omol-Large, DPA-3.2-5M)도 DeePMD-kit 3.2.0 DPA3 descriptor 가 charge_spin 을 요구 -> 둘 다
        if isinstance(kind, tuple) and kind[1] == 'fparam':
            atoms.info['fparam'] = np.array([float(charge), float(mult)])
        atoms.info['charge_spin'] = np.array([int(charge), int(mult)])


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', choices=list(MODELS), required=True)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--task', choices=['omol', 'omat', 'omc', 'odac', 'oc20'], default='omol')
    args = ap.parse_args(argv)
    name = args.model
    if args.task != 'omol' and MODELS[name][2] != 'fairchem':
        ap.error('--task 는 fairchem 모델만')
    tag = name if args.task == 'omol' else f'{name}_{args.task}'
    from ase import Atoms

    d = np.load(args.input)
    keys, nat = d['key'], d['natoms']
    off = np.concatenate([[0], np.cumsum(nat)])
    n = len(keys) if args.limit is None else min(args.limit, len(keys))

    out = (args.output or HERE / 'results' / args.input.stem) / tag
    out.mkdir(parents=True, exist_ok=True)
    config = dict(model=name, env=MODELS[name][0], checkpoint=MODELS[name][1],
                  checkpoint_sha256=sha256(MODELS_DIR / MODELS[name][1]),
                  input=args.input.name, input_sha256=sha256(args.input), device=args.device,
                  spin_convention='multiplicity 2S+1 (OMol25)', task=args.task)
    cfg = out / 'config.json'
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError(f'{cfg} 설정이 다르다 — 다른 --output 을 쓸 것')
    cfg.write_text(json.dumps(config, indent=2), encoding='utf-8')

    result = out / 'results.csv'
    done = set()
    if result.exists():
        with result.open(newline='', encoding='utf-8') as f:
            done = {r['key'] for r in csv.DictReader(f) if r['status'] == 'ok'}
    pending = [i for i in range(n) if keys[i] not in done]
    print(json.dumps(dict(model=tag, input=args.input.name, selected=n, pending=len(pending))), flush=True)
    if not pending:
        print(f'done: {tag} (이미 완료)', flush=True); return 0

    calc = build(name, args.device, args.task)
    fdir = out / 'forces'; fdir.mkdir(exist_ok=True)
    part = len(list(fdir.glob('part_*.npz')))
    nfail = 0; t0 = time.time()
    buf_rows, buf_keys, buf_F = [], [], []

    def flush(w, f):
        nonlocal part, buf_rows, buf_keys, buf_F
        if buf_keys:
            np.savez_compressed(fdir / f'part_{part:05d}.npz', key=np.array(buf_keys),
                                natoms=np.array([len(x) for x in buf_F], np.int32),
                                forces=np.concatenate(buf_F).astype(np.float32))
            part += 1
        w.writerows(buf_rows); f.flush()
        buf_rows, buf_keys, buf_F = [], [], []

    with result.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0:
            w.writeheader()
        for k, i in enumerate(pending, 1):
            s, e = off[i], off[i + 1]
            atoms = Atoms(numbers=d['Z'][s:e], positions=d['pos'][s:e])
            q, m = int(d['charge'][i]), int(d['mult'][i])
            eref = float(d['e_ref'][i]); fref = d['f_ref'][s:e].astype(np.float64)
            rec = dict(key=keys[i], natoms=e - s, charge=q, mult=m, model=tag,
                       e_ref_eV='' if np.isnan(eref) else eref)
            start = time.monotonic()
            try:
                set_state(name, atoms, q, m, args.task)
                calc.reset(); atoms.calc = calc
                E = float(atoms.get_potential_energy()); F = np.asarray(atoms.get_forces(), np.float64)
                if not np.isfinite(E) or F.shape != (e - s, 3) or not np.isfinite(F).all():
                    raise ValueError('에너지/힘이 유한하지 않다')
                rec.update(status='ok', energy_eV=E, fmax_eV_per_A=float(np.linalg.norm(F, axis=1).max()))
                if not np.isnan(eref):
                    rec['e_err_eV'] = E - eref
                if np.isfinite(fref).all():
                    rec.update(f_mae_eV_per_A=float(np.abs(F - fref).mean()),
                               f_rmse_eV_per_A=float(np.sqrt(((F - fref) ** 2).mean())))
                buf_keys.append(keys[i]); buf_F.append(F)
            except Exception as exc:
                nfail += 1
                rec.update(status='failed', error=f'{type(exc).__name__}: {exc}'[:500])
                if 'out of memory' in str(exc).lower():
                    import torch; torch.cuda.empty_cache()
            rec['seconds'] = time.monotonic() - start
            buf_rows.append(rec)
            if len(buf_rows) >= CHUNK:
                flush(w, f)
            if k % 1000 == 0 or k == len(pending):
                print(f'{tag}: {k}/{len(pending)} fail={nfail} {time.time()-t0:.0f}s', flush=True)
        flush(w, f)
    print(f'done: {tag} fail={nfail} total={time.time()-t0:.0f}s', flush=True)
    return 1 if nfail else 0


if __name__ == '__main__':
    sys.exit(main())
