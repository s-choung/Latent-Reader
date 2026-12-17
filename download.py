#!/usr/bin/env python3
"""Download the exact Homo_bench checkpoints and verify their SHA-256 hashes.

Python 3.10+. Hugging Face sources additionally require huggingface_hub.
Run --list to see model IDs; downloads require --models ID... or --all.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def target_path(root: Path, checkpoint: str) -> Path:
    relative = PurePosixPath(checkpoint)
    if relative.is_absolute() or '..' in relative.parts or '\\' in checkpoint or ':' in checkpoint:
        raise ValueError(f'Invalid checkpoint path: {checkpoint}')
    target = root.joinpath(*relative.parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f'Checkpoint escapes destination: {checkpoint}')
    return target


def verify(path: Path, model: dict) -> None:
    actual = sha256(path)
    if actual != model['sha256']:
        raise ValueError(f'SHA-256 mismatch: expected {model["sha256"]}, got {actual}')


def fetch(model: dict, destination: Path) -> None:
    # Stage on the same filesystem; install only after successful verification.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.download-', dir=destination.parent) as staging:
        stage = Path(staging)
        if model['hf_repo_id']:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise RuntimeError('Install Hugging Face support: python -m pip install huggingface_hub') from exc
            # The official client handles HF_TOKEN / cached login and CDN credentials.
            # Gated access is granted by the original distributor, not by this script.
            downloaded = Path(hf_hub_download(
                repo_id=model['hf_repo_id'], filename=model['hf_filename'],
                revision=model['revision'], local_dir=stage,
            ))
        else:
            downloaded = stage / 'checkpoint.part'
            request = urllib.request.Request(model['download_url'], headers={
                'User-Agent': 'Homo_bench-checkpoint-downloader/1.0',
            })
            with urllib.request.urlopen(request, timeout=120) as source, downloaded.open('wb') as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
        verify(downloaded, model)
        downloaded.replace(destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--list', action='store_true', help='List model IDs and access requirements; no download')
    action.add_argument('--models', nargs='+', metavar='ID', help='Download/check selected model IDs')
    action.add_argument('--all', action='store_true', help='Download/check every checkpoint in the catalog (see --list for count and size)')
    parser.add_argument('--dest', type=Path, default=HERE / 'weights', help='Weight root (default: model/weights)')
    parser.add_argument('--verify-only', action='store_true', help='Check local files without any network requests')
    args = parser.parse_args(argv)
    catalog = json.loads((HERE / 'models.json').read_text(encoding='utf-8'))['models']
    by_id = {model['model_id']: model for model in catalog}
    if args.list:
        for model in catalog:
            access = 'gated' if model['gated'] else 'public'
            print(f'{model["model_id"]:24} {access:6} {model["size_bytes"] / 1e6:9.1f} MB  {model["label"]}')
        print(f'{len(catalog)} models; {sum(m["size_bytes"] for m in catalog) / 1e9:.2f} GB total')
        return 0
    ids = list(by_id) if args.all else list(dict.fromkeys(args.models))
    unknown = [mid for mid in ids if mid not in by_id]
    if unknown:
        parser.error('Unknown model ID(s): ' + ', '.join(unknown) + '; see --list')
    root = args.dest.expanduser().resolve()
    failures = 0
    for mid in ids:
        model = by_id[mid]
        try:
            destination = target_path(root, model['checkpoint'])
            if destination.exists():
                verify(destination, model)
                print(f'OK {mid}: {destination}', flush=True)
            elif args.verify_only:
                raise FileNotFoundError(f'Missing checkpoint: {destination}')
            else:
                print(f'Downloading {mid} ({model["size_bytes"] / 1e6:.1f} MB)', flush=True)
                fetch(model, destination)
                print(f'OK {mid}: {destination}', flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            failures += 1
            print(f'ERROR {mid}: {exc}', file=sys.stderr, flush=True)
            if model['gated'] and not args.verify_only:
                print(f'Access: accept/request the terms at {model["source_url"]}, then run hf auth login or set HF_TOKEN.', file=sys.stderr)
        except Exception as exc:
            # HF client exceptions vary by version. Continue selected models, but
            # return failure and never promote an unverified checkpoint.
            failures += 1
            print(f'ERROR {mid}: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
            if model['gated'] and not args.verify_only:
                print(f'Access: {model["source_url"]}; authenticate with hf auth login / HF_TOKEN.', file=sys.stderr)
    print(f'{len(ids) - failures}/{len(ids)} checkpoint(s) verified', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
