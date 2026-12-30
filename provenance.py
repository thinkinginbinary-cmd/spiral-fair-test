"""Portable evidence for a completed fit. Checksums detect drift, not forged data."""
import hashlib
import json


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def annotations(root):
    folder = root / 'eval'
    fibers = sorted(p for p in (folder / 'fibers').rglob('*') if p.is_file())
    if not fibers:
        raise ValueError('missing held-out fibers')
    files = [folder / 'same_windings.json', folder / 'relative_windings.json', *fibers]
    return digest({f.relative_to(folder).as_posix(): file_hash(f) for f in files})


def receipt(folder, inputs):
    files = ('config.json', 'compare.json', 'eval_pcls/config.json',
             'eval_pcls/compare.json', 'eval_pcls/satisfied_fitted.json')
    return {'annotations': inputs, 'files': {f: file_hash(folder / f) for f in files}}
