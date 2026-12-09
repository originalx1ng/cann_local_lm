"""Download a VM image only when its caller supplies the expected SHA-256."""
import argparse
import hashlib
from pathlib import Path
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True, help='Ubuntu cloud-image OVA URL')
    parser.add_argument('--sha256', required=True, help='Expected digest from the image publisher')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'local/ubuntu-verified.ova')
    args = parser.parse_args()
    expected = args.sha256.lower()
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        parser.error('--sha256 must contain exactly 64 hexadecimal characters')
    if args.output.exists():
        with args.output.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() == expected:
                print('Verified existing image:', args.output)
                return
        parser.error('Output already exists with a different hash; choose another --output')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + '.part')
    digest = hashlib.sha256()
    with urllib.request.urlopen(args.url, timeout=60) as response, partial.open('wb') as output:
        while chunk := response.read(8 * 1024 * 1024):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != expected:
        raise RuntimeError('SHA-256 mismatch; the .part file has not been promoted to an OVA')
    partial.replace(args.output)
    print('Verified:', args.output)


if __name__ == '__main__':
    main()
