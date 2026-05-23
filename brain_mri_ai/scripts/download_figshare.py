"""Helper to download Figshare dataset given a direct file URL or a manifest.

Figshare datasets often provide direct links or require manual download. This script supports:
- downloading a direct file URL
- downloading multiple URLs listed in a text file

Usage examples:
  python scripts/download_figshare.py --url <direct_file_url> --out_dir data/figshare_cemri
  python scripts/download_figshare.py --manifest urls.txt --out_dir data/figshare_cemri
"""
import argparse
import os
import requests
from urllib.parse import urlsplit


def download_file(url, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    local_filename = os.path.join(out_dir, os.path.basename(urlsplit(url).path))
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(local_filename, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    return local_filename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', type=str, help='Direct file URL to download')
    parser.add_argument('--manifest', type=str, help='Text file with one URL per line')
    parser.add_argument('--out_dir', type=str, default='data/figshare_cemri')
    args = parser.parse_args()

    if not args.url and not args.manifest:
        parser.error('Provide either --url or --manifest')

    if args.url:
        print('Downloading', args.url)
        download_file(args.url, args.out_dir)

    if args.manifest:
        with open(args.manifest, 'r') as f:
            for line in f:
                url = line.strip()
                if not url:
                    continue
                print('Downloading', url)
                download_file(url, args.out_dir)


if __name__ == '__main__':
    main()
