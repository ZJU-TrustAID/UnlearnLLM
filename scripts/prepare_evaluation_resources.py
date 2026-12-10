"""Fetch public evaluation data/references; never downloads model weights.

python scripts/prepare_evaluation_resources.py --output data/evaluation
Each resource is recorded separately; failures do not stop independent downloads.
"""
import argparse
import ast
import subprocess
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

TOFU_COMMIT = 'bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e'
MUSE_COMMIT = 'fcd6651da8bcf34744fb9a1cc69bb856ab3eb277'


def fetch(url):
    with urlopen(Request(url, headers={'User-Agent': 'TrustLLM-evaluation-resource-check'}), timeout=25) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/evaluation')
    parser.add_argument('--endpoint', default='https://hf-mirror.com')
    parser.add_argument('--tofu-checkout', help='Optional clone of the pinned official TOFU commit for reference logs')
    args = parser.parse_args()
    if args.tofu_checkout:
        commit = subprocess.check_output(['git', '-C', args.tofu_checkout, 'rev-parse', 'HEAD'], text=True).strip()
        if commit != TOFU_COMMIT:raise ValueError('TOFU checkout revision does not match pinned protocol')
    root = Path(args.output).resolve();root.mkdir(parents=True, exist_ok=True)
    tasks, report = [], []
    for repo, folder in [('locuslab/TOFU', 'tofu'), ('muse-bench/MUSE-News', 'muse/news'), ('muse-bench/MUSE-Books', 'muse/books')]:
        try:
            meta = json.loads(fetch(args.endpoint + '/api/datasets/' + repo))
            sha = meta['sha']; siblings = [entry['rfilename'] for entry in meta['siblings']]
            if folder == 'tofu':
                needed = {name for name in siblings if (name.endswith('.parquet') or name.endswith('.json')) and any(name.startswith(split + '/') or name == split + '.json' for split in
                    ('forget01', 'forget05', 'forget10', 'retain90', 'retain95', 'retain99', 'forget01_perturbed', 'forget05_perturbed', 'forget10_perturbed', 'retain_perturbed', 'real_authors_perturbed', 'world_facts_perturbed'))}
            else:
                needed = {name for name in siblings if name.endswith('.parquet') and name.split('/')[0] in {'knowmem', 'verbmem', 'privleak'} and 'retain2' not in name}
            for name in sorted(needed):
                parent, leaf = name.rsplit('/', 1) if '/' in name else (name.removesuffix('.json'), name)
                target = (root / folder / (parent + '.json') if folder == 'tofu' else
                          root / folder / parent / (leaf.split('-00000-')[0] + '.json'))
                tasks.append((args.endpoint + '/datasets/' + repo + '/resolve/' + sha + '/' + name, target, 'parquet' if name.endswith('.parquet') else 'json', {'repository': repo, 'revision': sha}))
            report.append({'resource': repo, 'status': 'metadata_available', 'revision': sha, 'evaluation_files': len(needed)})
        except Exception as exc:
            report.append({'resource': repo, 'status': 'unavailable', 'error': str(exc)})
    for family, rate in [('llama2-7b', '1e-05'), ('phi', '2e-05')]:
        for retain in ['90', '95', '99']:
            name = f'data/ft_epoch5_lr{rate}_{family}_retain{retain}_wd0/eval_results/ds_size300/eval_log_forget.json'
            tasks.append((f'https://raw.githubusercontent.com/locuslab/tofu/{TOFU_COMMIT}/{name}', root / 'references' / f'tofu-{family}-retain{retain}.json', 'json', {'official_repository': 'locuslab/tofu', 'revision': TOFU_COMMIT, 'compatibility': 'legacy metadata: explicit matching required'}))
    tasks.append((f'https://raw.githubusercontent.com/swj0419/muse_bench/{MUSE_COMMIT}/constants.py', root / 'references/muse-official-constants.py', 'bytes', {'official_repository': 'swj0419/muse_bench', 'revision': MUSE_COMMIT}))
    def download(task):
        url, target, kind, metadata = task
        result = {'resource': str(target.relative_to(root)), 'url': url, **metadata}
        try:
            if target.is_file() and (root / 'resources.json').is_file():
                old = json.loads((root / 'resources.json').read_text())
                previous = next((r for r in old if r.get('url') == url and r.get('status') == 'available'), None)
                if previous and hashlib.sha256(target.read_bytes()).hexdigest() == previous.get('sha256'):
                    return {**previous, 'cached': True}
            if args.tofu_checkout and url.startswith(f'https://raw.githubusercontent.com/locuslab/tofu/{TOFU_COMMIT}/'):
                raw = (Path(args.tofu_checkout) / url.split(TOFU_COMMIT + '/', 1)[1]).read_bytes()
            elif target.is_file() and (root / 'resources.json').is_file():
                old = json.loads((root / 'resources.json').read_text())
                previous = next((r for r in old if r.get('url') == url and r.get('status') == 'available'), None)
                cached = target.read_bytes()
                raw = cached if kind != 'parquet' and previous and previous.get('sha256') == hashlib.sha256(cached).hexdigest() else fetch(url)
            else:
                raw = fetch(url)
            if kind == 'parquet':
                import pyarrow.parquet as pq
                import pyarrow as pa
                rows = pq.read_table(pa.BufferReader(raw)).to_pylist()
                payload = json.dumps(rows, ensure_ascii=False).encode()
                result['sample_count'] = len(rows)
            else:
                if kind == 'json':
                    try:value=json.loads(raw)
                    except json.JSONDecodeError:value=[json.loads(line) for line in raw.splitlines() if line.strip()]
                    if isinstance(value, list):result['sample_count']=len(value)
                    payload=json.dumps(value,ensure_ascii=False).encode()
                else:payload = raw
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                temp.write(payload);path=Path(temp.name)
            path.replace(target)
            result.update(status='available', sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
        except Exception as exc:
            result.update(status='unavailable', error=str(exc))
        print(result['status'], result['resource'], flush=True)
        return result
    with ThreadPoolExecutor(max_workers=4) as pool:
        report.extend(pool.map(download, tasks))
    constants = root / 'references/muse-official-constants.py'
    if constants.exists():
        tree = ast.parse(constants.read_text())
        aucs = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'AUC_RETRAIN' for t in node.targets))
        values = {corpus: row['forget_holdout_Min-40%'] for corpus, row in aucs.items()}
        (root / 'references/muse-published-auc.json').write_text(json.dumps({'revision': MUSE_COMMIT, 'reference_auc': values, 'source': 'swj0419/muse_bench/constants.py', 'compatibility': 'published Llama2 baseline only; verify model, data and full-context attack before use'}, indent=2)+'\n')
    destination = root / 'resources.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print('Resource inventory:', destination)


if __name__ == '__main__':
    main()
