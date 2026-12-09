"""Rebuild the large data files (not in git) from the split archive in this folder.

    python gpu_run/restore_data.py          # run from the repository root

Checks every part's SHA-256, joins the parts, checks the whole archive, and extracts it into data/.
"""
import hashlib
import io
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    sums = {}
    for line in (HERE / 'SHA256SUMS').read_text().split('\n'):
        if line.strip():
            digest, name = line.split()
            sums[name] = digest
    parts = sorted(HERE.glob('data.tar.gz.part*'))
    if not parts:
        sys.exit('No data.tar.gz.part* files here. Did the clone finish? (git lfs is NOT needed)')
    buf = io.BytesIO()
    for p in parts:
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != sums.get(p.name):
            sys.exit(f'{p.name} is corrupt or incomplete: re-download it (git checkout -- gpu_run/{p.name})')
        buf.write(data)
        print('ok', p.name)
    if hashlib.sha256(buf.getvalue()).hexdigest() != sums['data.tar.gz']:
        sys.exit('Joined archive does not match: a part is missing')
    buf.seek(0)
    with tarfile.open(fileobj=buf, mode='r:gz') as t:
        for m in t.getmembers():
            if not m.name.startswith('data/') or '..' in m.name:
                sys.exit(f'Unexpected path in archive: {m.name}')
        t.extractall(ROOT)
        for m in t.getmembers():
            print(f'restored {m.name} ({m.size / 2**20:.1f} MB)')
    print('Done. Data is in place.')


if __name__ == '__main__':
    main()
