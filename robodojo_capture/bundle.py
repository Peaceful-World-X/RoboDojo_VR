"""Stdlib-only portable RoboDojo source bundles (Python 3.10+).

Run ``python -m robodojo_capture.bundle --help``. This packages source, not an
Isaac/container image, model weights, datasets, or a tested GPU environment.
External Assets must be supplied on the target and mounted by the launcher at
/workspace/RoboDojo/Assets. Verification of files is not a simulator smoke test.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tarfile

TOP_DIRS = {'src', 'env', 'env_cfg', 'task', 'utils', 'scripts', 'docker', 'third_party', 'XPolicyLab'}
TOP_FILES = {'Dockerfile', 'pyproject.toml', 'setup.py', 'setup.cfg', 'requirements.txt', '.dockerignore', '.gitmodules'}
EXCLUDED = {'.git', '.hg', '.svn', '__pycache__', '.cache', '.venv', 'venv', 'node_modules', '.pytest_cache', '.mypy_cache', '.ruff_cache', 'secrets', '.ssh', '.aws', '.azure', '.config', '.credentials'}
# These names also occur in Python packages (e.g. isaaclab.utils.datasets).
# Keep them separate from secrets so materialized links and archives allow code.
DATA_DIRS = {'cache', 'caches', 'logs', 'log', 'datasets', 'dataset', 'checkpoints', 'checkpoint', 'weights', 'eval_result', 'eval_results', 'results', 'outputs', 'wandb'}
BINARY_SUFFIXES = {'.pyc', '.pyo', '.pth', '.pt', '.ckpt', '.safetensors', '.onnx', '.h5', '.hdf5', '.mp4', '.avi', '.tar', '.gz', '.zip'}
REQUIRED = ('pyproject.toml', 'scripts/internal/task_inventory.py', 'scripts/eval_policy.sh', 'task/RoboDojo/config/_task.yml', 'src/eval_client/main.py', 'env/seed_manager/seed_manager.py')
ASSET_DIRS = ('Background', 'Eval_Layout', 'Material', 'Object', 'Robots', 'Room', 'Sensor', 'Traj')
DEFAULT_LIMIT = 10 * 1024**3


def sensitive(name):
    n = name.lower()
    return (n in EXCLUDED or n.startswith('.env') or n.startswith(('id_rsa', 'id_ed25519', 'id_dsa', 'id_ecdsa'))
            or any(s in n for s in ('credential', 'secret', 'access_token', 'auth_token', 'private_key'))
            or n.endswith(('.pem', '.key', '.p12', '.pfx')) or n in {'.netrc', '.npmrc', '.pypirc'})


def excluded(name, assets=False):
    if name.upper().startswith(('LICENSE', 'COPYING', 'NOTICE')):
        return False
    return sensitive(name) or name.lower().startswith(('.venv', 'venv.')) or (not assets and (Path(name).suffix.lower() in BINARY_SUFFIXES or name.endswith('.egg-info')))


def contains_python_source(path):
    """Recognize packages and namespace packages without following data links."""
    if path.is_symlink() or not path.is_dir():
        return False
    for root, directories, files in os.walk(path, followlinks=False):
        directories[:] = [name for name in directories if not excluded(name)]
        if any(Path(name).suffix.lower() in {'.py', '.pyi'} and not excluded(name)
               for name in files):
            return True
    return False


def safe_relative(value):
    if not isinstance(value, str) or '\\' in value:
        raise ValueError('invalid relative path')
    p = PurePosixPath(value)
    if p.is_absolute() or not p.parts or any(x in ('', '.', '..') for x in value.split('/')):
        raise ValueError('unsafe relative path: ' + value)
    return Path(*p.parts)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def plan_files(source, assets_mode='external', max_copy_bytes=DEFAULT_LIMIT):
    """Use metadata only; materialize internal links and explicitly requested assets."""
    source = Path(source).resolve(strict=True)
    files, skipped, runtime_generated = [], [], []
    total = 0

    def walk(path, relative, ancestors=frozenset(), assets=False):
        nonlocal total
        if len(relative.parts) == 5 and relative.parts[:3] == ('RoboDojo', 'XPolicyLab', 'policy') and relative.name == 'data':
            skipped.append(relative.as_posix())
            return
        if relative.as_posix() == 'RoboDojo/third_party/IsaacLab/_isaac_sim' and path.is_symlink():
            runtime_generated.append({'path': relative.as_posix(), 'reason': 'Isaac runtime installed by target image/pip; recreate link on target if needed'})
            return
        if excluded(path.name, assets) or (
            path.name.lower() in DATA_DIRS and (assets or not contains_python_source(path))
        ):
            skipped.append(relative.as_posix())
            return
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError('unresolvable source path/link: ' + relative.as_posix()) from exc
        if path.is_symlink():
            if not assets and not resolved.is_relative_to(source):
                raise ValueError('non-asset link escapes source: ' + relative.as_posix())
            if any(sensitive(part) for part in resolved.parts):
                skipped.append(relative.as_posix())
                return
        mode = resolved.stat().st_mode
        if stat.S_ISDIR(mode):
            key = (resolved.stat().st_dev, resolved.stat().st_ino)
            if key in ancestors:
                raise ValueError('symlink directory cycle: ' + relative.as_posix())
            for child in sorted(path.iterdir()):
                walk(child, relative / child.name, ancestors | {key}, assets)
        elif stat.S_ISREG(mode):
            size = resolved.stat().st_size
            total += size
            if total > max_copy_bytes:
                raise ValueError(f'copy size {total} exceeds --max-copy-bytes {max_copy_bytes}')
            files.append((resolved, relative, size))
        else:
            raise ValueError('unsupported special file: ' + relative.as_posix())

    for child in sorted(source.iterdir()):
        if child.name == 'Assets':
            if assets_mode == 'copy':
                walk(child, Path('RoboDojo/Assets'), assets=True)
        elif child.name in TOP_DIRS or child.name in TOP_FILES or child.name.upper().startswith(('LICENSE', 'COPYING', 'NOTICE', 'README')):
            walk(child, Path('RoboDojo') / child.name)
        else:
            skipped.append(child.name)
    if assets_mode == 'copy' and not (source / 'Assets').is_dir():
        raise ValueError('Assets missing for explicit copy')
    paths = {p.as_posix() for _, p, _ in files}
    missing = [p for p in REQUIRED if 'RoboDojo/' + p not in paths]
    for directory in ('third_party', 'XPolicyLab'):
        if not any(p.startswith('RoboDojo/' + directory + '/') for p in paths):
            missing.append(directory)
    if missing:
        raise ValueError('required source missing: ' + ', '.join(missing))
    return files, {'bytes': total, 'files': len(files), 'directories': len({str(p.parent) for _, p, _ in files}), 'skipped': skipped, 'runtime_generated': runtime_generated}


def stage(source, output, assets_mode='external', dry_run=False, max_copy_bytes=DEFAULT_LIMIT):
    if assets_mode not in ('external', 'copy') or max_copy_bytes < 0:
        raise ValueError('invalid assets mode or copy limit')
    source, output = Path(source).resolve(strict=True), Path(output).absolute()
    if os.path.lexists(output):
        raise ValueError('output already exists')
    if output.resolve().is_relative_to(source):
        raise ValueError('output must be outside source')
    files, summary = plan_files(source, assets_mode, max_copy_bytes)
    summary.update(assets_mode=assets_mode, dry_run=dry_run)
    if dry_run:
        return summary
    parent = output.parent
    while not parent.exists():
        parent = parent.parent
    if shutil.disk_usage(parent).free < summary['bytes'] + 1024 * 1024:
        raise ValueError('insufficient free space')
    output.mkdir(parents=True, exist_ok=False)
    try:
        manifest = []
        for src, rel, size in files:
            target = output / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if src.stat().st_size != size:
                raise ValueError('source changed while staging: ' + str(rel))
            shutil.copyfile(src, target)
            target.chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)
            manifest.append({'path': rel.as_posix(), 'size': target.stat().st_size, 'sha256': digest(target)})
        metadata = {'schema': 1, 'assets_mode': assets_mode, 'assets_mount': '/workspace/RoboDojo/Assets',
                    'assets_required_directories': list(ASSET_DIRS), 'required_source': list(REQUIRED),
                    'limitations': 'Source bundle only; supply licensed runtime, GPU drivers, policy weights and target Assets separately.',
                    'runtime_generated': summary['runtime_generated'],
                    'summary': summary}
        meta = output / 'bundle.json'
        meta.write_text(json.dumps(metadata, indent=2) + '\n')
        manifest.append({'path': 'bundle.json', 'size': meta.stat().st_size, 'sha256': digest(meta)})
        (output / 'manifest.json').write_text(json.dumps({'schema': 1, 'files': manifest}, indent=2) + '\n')
    except BaseException:
        shutil.rmtree(output)
        raise
    return summary


def read_simple_yaml(path):
    """Strict subset used by official _task.yml: indentation mappings + scalars.

    Reject YAML constructs we cannot understand instead of silently accepting
    anchors, sequences, duplicate keys or multiline values. No PyYAML required.
    """
    root, stack = {}, [(-1, {})]
    stack[0] = (-1, root)
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = re.split(r'\s+#', raw, 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        m = re.fullmatch(r'( *)([A-Za-z_][A-Za-z_0-9-]*):(?: +(.*))?', line)
        if not m or '\t' in raw:
            raise ValueError(f'unsupported YAML at {path}:{number}')
        indent, key, text = len(m[1]), m[2], m[3]
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if key in parent:
            raise ValueError('duplicate YAML key: ' + key)
        if text is None:
            value = {}
        elif re.fullmatch(r'-?\d+', text):
            value = int(text)
        elif text in ('true', 'false'):
            value = text == 'true'
        elif text.startswith(('"', "'")):
            value = ast.literal_eval(text)
        elif re.fullmatch(r'[A-Za-z0-9_./-]+', text):
            value = text
        else:
            raise ValueError('unsupported YAML scalar: ' + text)
        parent[key] = value
        if isinstance(value, dict):
            stack.append((indent, value))
    return root


def inventory(source, assets=None, config='arx_x5', seeds=(0, 1, 2)):
    source = Path(source)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', config):
        raise ValueError('invalid environment config')
    if not (source / 'env_cfg' / (config + '.yml')).is_file():
        raise ValueError('unknown environment config: ' + config)
    if len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('invalid or duplicate seeds')
    tree = ast.parse((source / 'scripts/internal/task_inventory.py').read_text())
    groups = None
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == 'DIMENSION_TASKS' for t in targets):
            groups = ast.literal_eval(node.value)
    if not isinstance(groups, dict) or 'generalization' not in groups:
        raise ValueError('missing static DIMENSION_TASKS')
    bases = [t for tasks in groups.values() for t in tasks]
    if len(bases) != 42 or len(set(bases)) != 42 or len(groups['generalization']) != 12:
        raise ValueError('expected 42 logical tasks and 12 generalization tasks')
    if any(not isinstance(t, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', t) for t in bases):
        raise ValueError('invalid task name')
    configs = {t for t in bases} | {t + '_random' for t in groups['generalization']}
    task_config = source / 'task/RoboDojo/config'
    actual = {p.stem for p in task_config.glob('*.yml') if not p.name.startswith('_')}
    if actual != configs:
        raise ValueError('task configurations inconsistent: ' + str(sorted(actual ^ configs)))
    settings = read_simple_yaml(task_config / '_task.yml')
    common, overrides = settings.get('common', {}), settings.get('tasks', {})
    if set(overrides) - configs:
        raise ValueError('unknown _task.yml configuration')
    layouts = Path(assets) if assets else source / 'Assets'
    layouts = layouts / 'Eval_Layout/RoboDojo' / config
    rows, extras = [], []
    seed_entries = {seed: list((layouts / str(seed)).iterdir()) for seed in sorted(seeds)}
    for dimension, tasks in groups.items():
        for base in tasks:
            for task in ([base, base + '_random'] if dimension == 'generalization' else [base]):
                expected = 25 if dimension == 'generalization' else 50
                count = overrides.get(task, {}).get('eval_nums', common.get('eval_nums'))
                if type(count) is not int or count != expected:
                    raise ValueError('eval_nums inconsistent for ' + task)
                module = source / 'task/RoboDojo/tasks' / (task + '.py')
                if not module.is_file() or not any(isinstance(n, ast.ClassDef) and n.name == task for n in ast.parse(module.read_text()).body):
                    raise ValueError('missing task class: ' + task)
                pattern = re.compile(re.escape(task) + r'_(\d+)\.json')
                for seed in sorted(seeds):
                    directory = layouts / str(seed)
                    matches = [(int(m[1]), p) for p in seed_entries[seed] if (m := pattern.fullmatch(p.name)) and p.is_file()]
                    matches.sort(key=lambda item: item[0])
                    if len(matches) < expected or len({n for n, _ in matches}) != len(matches):
                        raise ValueError(f'layout count/suffix mismatch for {task} seed {seed}: {len(matches)} < {expected} or duplicate suffix')
                    if len(matches) > expected:
                        extras.append({'task': task, 'seed': seed, 'available': len(matches), 'selected': expected})
                    # Official evaluation stops after eval_nums; retain enumeration
                    # order even when a machine has additional collected layouts.
                    for index, (suffix, path) in enumerate(matches[:expected]):
                        rows.append({'logical_task': base, 'task': task, 'dimension': dimension,
                                     'variant': 'random' if task != base else 'standard', 'config': config,
                                     'seed': seed, 'enumeration_id': index, 'filename_suffix': suffix,
                                     'layout': (Path('Assets/Eval_Layout/RoboDojo') / config / str(seed) / path.name).as_posix()})
    return {'counts': {'logical_tasks': 42, 'configurations': 54, 'seeds': len(seeds), 'scenarios': len(rows)},
            'extra_layouts': extras, 'scenarios': rows}


def verify(bundle, assets=None):
    root = Path(bundle).resolve(strict=True)
    errors = []
    for p in root.rglob('*'):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            errors.append('unsafe staged entry: ' + str(p.relative_to(root)))
    if errors:
        return {'source_valid': False, 'runtime_ready': False, 'errors': errors, 'assets_errors': []}
    manifest = json.loads((root / 'manifest.json').read_text())
    listed = set()
    for row in manifest['files']:
        rel = safe_relative(row['path'])
        name = rel.as_posix()
        if name in listed:
            errors.append('duplicate manifest entry: ' + name)
        listed.add(name)
        p = root / rel
        if not p.is_file():
            errors.append('missing: ' + name)
        elif p.stat().st_size != row['size'] or digest(p) != row['sha256']:
            errors.append('hash/size mismatch: ' + name)
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual != listed | {'manifest.json'}:
        errors.append('unlisted files or invalid manifest coverage')
    for name in REQUIRED:
        if 'RoboDojo/' + name not in listed:
            errors.append('required source missing: ' + name)
    metadata = json.loads((root / 'bundle.json').read_text())
    if metadata.get('assets_mode') not in ('copy', 'external'):
        errors.append('invalid assets mode')
    asset_root = Path(assets) if assets else root / 'RoboDojo/Assets'
    asset_errors = ['missing asset directory: ' + d for d in ASSET_DIRS if not (asset_root / d).is_dir()]
    if not asset_errors:
        try:
            inventory(root / 'RoboDojo', asset_root)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            asset_errors.append(str(exc))
    return {'source_valid': not errors, 'assets_ready': not asset_errors, 'runtime_ready': not errors and not asset_errors,
            'runtime_check_scope': 'static source and asset layout checks only; no GPU/runtime smoke test',
            'errors': errors, 'assets_errors': asset_errors}


def archive(bundle, output):
    root, output = Path(bundle).resolve(strict=True), Path(output).absolute()
    if os.path.lexists(output) or output.resolve().is_relative_to(root):
        raise ValueError('archive must be a new file outside the bundle')
    result = verify(root)
    if not result['source_valid']:
        raise ValueError('source verification failed: ' + str(result['errors']))
    entries = sorted(root.rglob('*'))
    for p in entries:
        if p.is_symlink() or any(sensitive(x) for x in p.relative_to(root).parts):
            raise ValueError('unsafe archive entry: ' + str(p))
    created = False
    try:
        with output.open('xb') as stream:
            created = True
            with tarfile.open(fileobj=stream, mode='w:gz', dereference=False) as tar:
                for p in entries:
                    if p.is_symlink():
                        raise ValueError('symlink changed during archive')
                    info = tar.gettarinfo(str(p), arcname=p.relative_to(root).as_posix())
                    if not (info.isdir() or info.isreg()):
                        raise ValueError('non-regular tar entry')
                    info.uid = info.gid = 0
                    info.uname = info.gname = ''
                    if info.isreg():
                        with p.open('rb') as f:
                            tar.addfile(info, f)
                    else:
                        tar.addfile(info)
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise
    return {'archive': str(output), 'bytes': output.stat().st_size}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('stage')
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--assets-mode', choices=('external', 'copy'), default='external')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--max-copy-bytes', type=int, default=DEFAULT_LIMIT)
    p = sub.add_parser('inventory')
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--assets', type=Path)
    p.add_argument('--config', default='arx_x5')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--format', choices=('json', 'csv'), default='json')
    p.add_argument('--output', type=Path)
    p = sub.add_parser('verify')
    p.add_argument('--bundle', required=True, type=Path)
    p.add_argument('--assets', type=Path)
    p.add_argument('--require-ready', action='store_true')
    p = sub.add_parser('archive')
    p.add_argument('--bundle', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop('command')
    try:
        if command == 'inventory':
            fmt, output = args.pop('format'), args.pop('output')
            result = inventory(**args)
            stream = output.open('x') if output else sys.stdout
            try:
                if fmt == 'json':
                    json.dump(result, stream, indent=2)
                    stream.write('\n')
                else:
                    writer = csv.DictWriter(stream, fieldnames=list(result['scenarios'][0]))
                    writer.writeheader()
                    writer.writerows(result['scenarios'])
            finally:
                if output:
                    stream.close()
            return 0
        require_ready = args.pop('require_ready', False)
        result = {'stage': stage, 'verify': verify, 'archive': archive}[command](**args)
        print(json.dumps(result, indent=2))
        if command == 'verify' and not result['runtime_ready' if require_ready else 'source_valid']:
            return 1
        return 0
    except (OSError, ValueError, KeyError, TypeError, SyntaxError, RuntimeError) as exc:
        print('bundle: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
