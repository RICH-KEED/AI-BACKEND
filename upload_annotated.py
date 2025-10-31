#!/usr/bin/env python3
"""Upload a local annotated image to Cloudinary using env vars.

Usage:
    python upload_annotated.py --file logs/annotated_20251031T071344264308.jpg

This script mirrors the sanitization and config checks used by main.upload_to_cloudinary
but runs standalone for ad-hoc uploads.
"""
import os
import sys
import json
from dotenv import load_dotenv

try:
    import cloudinary
    import cloudinary.uploader
except Exception as e:
    cloudinary = None


def _clean(v):
    if not v:
        return None
    v2 = str(v).strip()
    if (v2.startswith('"') and v2.endswith('"')) or (v2.startswith("'") and v2.endswith("'")):
        v2 = v2[1:-1]
    return v2


def _mask(v):
    if not v:
        return None
    s = str(v)
    if len(s) <= 6:
        return '***'
    return f"{s[:4]}...{s[-4:]}"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', '-f', required=True, help='Path to local image file to upload')
    args = parser.parse_args()

    load_dotenv()

    if cloudinary is None:
        print(json.dumps({'status': 'error', 'detail': 'cloudinary_sdk_missing'}))
        return 2

    cloudinary_url = _clean(os.environ.get('CLOUDINARY_URL'))
    cloud_name = _clean(os.environ.get('CLOUDINARY_CLOUD_NAME'))
    api_key = _clean(os.environ.get('CLOUDINARY_API_KEY'))
    api_secret = _clean(os.environ.get('CLOUDINARY_API_SECRET'))

    print(json.dumps({'dotenv_loaded': True, 'cloudinary_env': {
        'cloudinary_url': bool(cloudinary_url),
        'cloud_name': bool(cloud_name),
        'api_key_present': bool(api_key),
        'api_secret_present': bool(api_secret),
        'masked_api_key': _mask(api_key)
    }}))

    if not (cloudinary_url or (cloud_name and api_key and api_secret)):
        print(json.dumps({'status': 'error', 'detail': 'no_cloudinary_config'}))
        return 3

    try:
        if cloudinary_url:
            cloudinary.config(cloudinary_url=cloudinary_url)
        else:
            cloudinary.config(cloud_name=cloud_name, api_key=api_key, api_secret=api_secret, secure=True)
    except Exception as e:
        print(json.dumps({'status': 'error', 'detail': f'cloudinary_config_failed: {e}'}))
        return 4

    # verify api key on config
    try:
        cfg = cloudinary.config()
        cfg_api_key = getattr(cfg, 'api_key', None)
    except Exception:
        cfg_api_key = None

    if not cfg_api_key:
        # Try parsing CLOUDINARY_URL ourselves as a fallback
        if cloudinary_url:
            import re
            m = re.match(r"cloudinary://(?P<key>[^:]+):(?P<secret>[^@]+)@(?P<name>.+)", cloudinary_url)
            if m:
                try:
                    parsed_key = m.group('key')
                    parsed_secret = m.group('secret')
                    parsed_name = m.group('name')
                    cloudinary.config(cloud_name=parsed_name, api_key=parsed_key, api_secret=parsed_secret, secure=True)
                    try:
                        cfg = cloudinary.config()
                        cfg_api_key = getattr(cfg, 'api_key', None)
                    except Exception:
                        cfg_api_key = None
                except Exception:
                    cfg_api_key = None
        if not cfg_api_key:
            print(json.dumps({'status': 'error', 'detail': 'cloudinary_config_missing_api_key', 'masked_api_key': _mask(api_key)}))
            return 5

    filepath = args.file
    if not os.path.exists(filepath):
        print(json.dumps({'status': 'error', 'detail': 'file_not_found', 'path': filepath}))
        return 6

    try:
        print(json.dumps({'status': 'uploading', 'path': filepath}))
        res = cloudinary.uploader.upload(filepath, resource_type='image')
        url = res.get('secure_url') or res.get('url')
        if url:
            print(json.dumps({'status': 'uploaded', 'url': url, 'raw': {k: res.get(k) for k in ['public_id','version','format','bytes']}}))
            return 0
        else:
            print(json.dumps({'status': 'error', 'detail': 'no_url_returned', 'raw': res}))
            return 7
    except Exception as e:
        print(json.dumps({'status': 'error', 'detail': str(e)}))
        return 8


if __name__ == '__main__':
    sys.exit(main())
