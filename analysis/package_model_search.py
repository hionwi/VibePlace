"""Package model-search evidence without raw recordings or feature matrices."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import zipfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['results','source','logs','output']:
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    if platform.system() != 'Linux':
        raise SystemExit('Package on the laboratory host')
    selected = {}
    for path in args.results.rglob('*'):
        if not path.is_file():
            continue
        rel = path.relative_to(args.results)
        if '__pycache__' in rel.parts or path.suffix == '.zip':
            continue
        include = (path.suffix in ['.json','.md','.png'] or
                   path.name == 'test_outputs.npz' or path.name.endswith('_oof.npz') or
                   rel.parts[0] == 'summary' or rel.parts[0].startswith('export-'))
        # Keep all selected neural refit checkpoints and their exact parameters.
        if rel.parts[0] in ['refit-mlp-v3','refit-pose-v3'] and path.name in ['checkpoint.pt','model.pt','parameters.npz']:
            include = True
        if include:
            selected['results/' + rel.as_posix()] = path
    for path in args.source.iterdir():
        if path.is_file() and path.suffix in ['.py','.json']:
            selected['source/'+path.name] = path
    log_names = ['cnn-v2','tabular-base','tabular-legacy','tabular-allviews','residual-v2',
                 'pose-v2','refit-mlp-v3','refit-cnn-v3','refit-pose-v3','refit-ridge-v3',
                 'export-tabular-fold0','export-pose-fold0','summarize-search','ensembles-v2','face-ridge']
    for name in log_names:
        for path in args.logs.glob(name+'*.log'):
            selected['logs/'+path.name] = path
    manifest = {'host': platform.node(), 'source_results': str(args.results),
                'scope': 'Selected model checkpoints, all completed-family test outputs and audit metadata. '
                         'Raw recordings, large feature matrices, and unselected candidate weights remain on the laboratory host.',
                'files': {name:{'bytes':path.stat().st_size,'sha256':digest(path)} for name,path in sorted(selected.items())}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name,path in sorted(selected.items()):
            archive.write(path,name)
        archive.writestr('package_manifest.json', json.dumps(manifest,indent=2))
    print(json.dumps({'archive':str(args.output),'files':len(selected),'bytes':args.output.stat().st_size,'sha256':digest(args.output)}))


if __name__ == '__main__':
    main()
