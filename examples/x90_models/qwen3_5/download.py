"""Fetch the pinned Qwen checkpoint manifest and verify every downloaded file."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.parse


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=here / 'source-manifest.json')
    parser.add_argument('--output', type=Path, default=here / 'output/hf')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if not manifest['Success']:
        raise ValueError('Invalid ModelScope source manifest')
    files = [e for e in manifest['Data']['Files'] if e['Type'] == 'blob' and not e['Path'].startswith('.')]
    curl = shutil.which('curl.exe') or shutil.which('curl')
    if not args.verify_only and not curl:
        parser.error('curl is required for resumable downloads')
    if not args.verify_only:
        args.output.mkdir(parents=True, exist_ok=True)

    def valid(path, entry):
        if not path.is_file() or path.stat().st_size != entry['Size']:
            return False
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest() == entry['Sha256']

    def fetch(entry):
        name = entry['Path']
        if Path(name).name != name:
            raise ValueError('Manifest must contain flat checkpoint files: ' + name)
        dest = args.output / name
        if valid(dest, entry):
            print('verified existing', name, flush=True)
            return
        if args.verify_only:
            raise ValueError('Missing or mismatched checkpoint file: ' + str(dest))
        part = dest.with_name(name + '.part')
        revision = urllib.parse.quote(entry['Revision'], safe='')
        url = f'https://modelscope.cn/models/Qwen/Qwen3.5-0.8B/resolve/{revision}/{urllib.parse.quote(name)}'
        subprocess.run([curl, '-fLsS', '--retry', '5', '--retry-delay', '2', '--connect-timeout', '20',
                        '--max-time', '1800', '-C', '-', '-o', str(part), url], check=True)
        if not valid(part, entry):
            raise ValueError('SHA-256 or size mismatch: ' + name)
        part.replace(dest)
        print('verified downloaded', name, flush=True)

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, files))
    print('CHECKPOINT_VERIFIED', args.output, flush=True)


if __name__ == '__main__':
    main()
