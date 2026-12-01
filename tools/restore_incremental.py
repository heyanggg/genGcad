"""Restore verified base archives plus an explicitly checksummed code/data layer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def destination(root, name):
    text = name.replace('\\', '/')
    if text.startswith('/') or re.match(r'^[A-Za-z]:', text) or '..' in text.split('/'):
        raise ValueError('Unsafe archive path')
    path = (root / text).resolve()
    if root not in path.parents:
        raise ValueError('Archive path escapes project')
    return path


def restore(metadata, directory, root, check_only=False, increment_only=False):
    root, directory = Path(root).resolve(), Path(directory).resolve()
    overlays = {item['path']: item for item in metadata.get('overlay_files', [])}
    # Later repository-only documentation updates need not repack immutable data ZIPs.
    # Recognize exact published bytes only; unknown local changes remain forbidden.
    repository_updates = {}
    for item in metadata.get('repository_file_updates', []):
        relative = destination(root, item['path']).relative_to(root).as_posix()
        if relative in repository_updates:
            raise ValueError('Duplicate repository file update')
        hashes = [item['sha256']] + list(item['previous_sha256'])
        if not all(re.fullmatch(r'[0-9a-f]{64}', value) for value in hashes):
            raise ValueError('Invalid repository update checksum')
        repository_updates[relative] = item
    archives = metadata['archives']
    if increment_only:
        baseline = metadata['base_manifest']
        manifest_path = destination(root, baseline['path'])
        if sha(manifest_path) != baseline['sha256']:
            raise ValueError('Base manifest checksum differs')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        records = [('formal_experiments/' + r['path'], r) for r in manifest['files']]
        records += [(r['path'], r) for r in manifest['project_files']]
        for relative, record in records:
            path = destination(root, relative)
            allowed = {record['sha256']}
            if relative in overlays:
                allowed.add(overlays[relative]['new_sha256'])
            if relative in repository_updates:
                allowed.add(repository_updates[relative]['sha256'])
            if not path.is_file() or sha(path) not in allowed:
                raise ValueError('Existing 17-group base differs or is incomplete: ' + relative)
        archives = [a for a in archives if a.get('role') == 'FR_MT_increment']
        if len(archives) != 1:
            raise ValueError('Expected exactly one FR-MT increment')
    if len({a['archive'] for a in archives}) != len(archives):
        raise ValueError('Duplicate archive filenames')
    paths = []
    for item in archives:
        if Path(item['archive']).name != item['archive']:
            raise ValueError('Archive must use a plain filename')
        path = directory / item['archive']
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('Archive checksum differs: ' + str(path))
        paths.append(path)
    simulated, operations = {}, []
    for archive in paths:
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
            if len(names) != len(set(names)):
                raise ValueError('Duplicate ZIP members')
            for member in bundle.infolist():
                if member.is_dir():
                    continue
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('ZIP symlinks are forbidden')
                target = destination(root, member.filename)
                if target.exists() and not target.is_file():
                    raise ValueError('Destination is not a regular file')
                with bundle.open(member) as source:
                    value = hashlib.sha256()
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        value.update(block)
                    incoming = value.hexdigest()
                relative = target.relative_to(root).as_posix()
                if relative not in simulated:
                    simulated[relative] = sha(target) if target.exists() else None
                current = simulated[relative]
                if current == incoming:
                    continue
                update = repository_updates.get(relative)
                if (update and current == update['sha256']
                        and incoming in update['previous_sha256']):
                    continue  # Preserve exact newer Git files over old archived copies.
                overlay = overlays.get(relative)
                if current is not None:
                    if not overlay:
                        raise ValueError('Existing file differs: ' + relative)
                    if current == overlay['new_sha256'] and incoming == overlay['base_sha256']:
                        continue  # Keep the verified newer file when restoring the older base.
                    if (current, incoming) != (overlay['base_sha256'], overlay['new_sha256']):
                        raise ValueError('Unrecognized local edit; refusing overwrite: ' + relative)
                operations.append((archive, member.filename, target, current, incoming))
                simulated[relative] = incoming
    print('PREFLIGHT_VERIFIED archives={} writes={} check_only={}'.format(len(paths), len(operations), check_only), flush=True)
    if check_only:
        return
    for archive, member, target, before, after in operations:
        now = sha(target) if target.exists() else None
        if now != before:
            raise ValueError('Destination changed after preflight: ' + str(target))
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(prefix='.restore-', dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                with zipfile.ZipFile(archive) as bundle, bundle.open(member) as source:
                    shutil.copyfileobj(source, output)
            if sha(temporary) != after:
                raise ValueError('Extracted file checksum differs')
            os.replace(temporary, target)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink()  # Only the temporary file created in this iteration.
    print('RESTORED. Run: python smartgen.py verify --full', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--increment-only', action='store_true', help='Verify existing base on disk; only require the new ZIP')
    args = parser.parse_args()
    restore(json.loads(args.metadata.read_text(encoding='utf-8')), args.directory, args.root,
            args.check_only, args.increment_only)


if __name__ == '__main__':
    main()
