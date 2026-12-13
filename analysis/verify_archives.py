"""Read-only ZIP CRC and source SHA-256 audit, executed on laboratory Linux."""
import argparse
import collections
import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if platform.system() != 'Linux':
        raise SystemExit('Execute on the laboratory Linux host.')
    records = []
    for source in sorted(a.data_root.glob('*.zip')):
        item = {'archive': source.name, 'compressed_bytes': source.stat().st_size}
        try:
            digest = hashlib.sha256()
            with source.open('rb') as f:
                for block in iter(lambda: f.read(2**20), b''):
                    digest.update(block)
            item['sha256'] = digest.hexdigest()
            with zipfile.ZipFile(source) as z:
                names = z.namelist()
                item.update(entry_count=len(names),
                            uncompressed_bytes=sum(i.file_size for i in z.infolist()),
                            duplicate_entry_names=[n for n,c in collections.Counter(names).items() if c>1],
                            bad_crc_entry=z.testzip(),
                            metadata_count=sum(n.endswith('/metadata.json') for n in names))
        except Exception as e:
            item['error'] = str(e)
        records.append(item)
        print(source.name, 'OK' if not item.get('error') and item.get('bad_crc_entry') is None else 'FAILED', flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({'host': platform.node(), 'python': platform.python_version(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'created_unix': time.time(), 'archives': records}, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
