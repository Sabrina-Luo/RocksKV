"""Native CPU entry points for RocksKV."""
import argparse
import json
from pathlib import Path
import urllib.request
from urllib.parse import urlsplit

PATCH = '02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    serve = sub.add_parser('serve', help='Native CPU HTTP API; GPU inference requires the external runtime')
    serve.add_argument('--db', type=Path, required=True)
    serve.add_argument('--library', type=Path, required=True)
    serve.add_argument('--port', type=int, default=8100)
    serve.add_argument('--patch-sha256', default=PATCH)
    call = sub.add_parser('call', help='Call the existing localhost HTTP API')
    call.add_argument('operation', choices=('health', 'create', 'get', 'history', 'patch', 'compact', 'cache-status'))
    call.add_argument('--url', default='http://127.0.0.1:8100')
    call.add_argument('--body', default='{}', help='JSON object passed unchanged to the API')
    args = parser.parse_args()
    if args.command == 'serve':
        import uvicorn
        from revkv.native.service import NativeRevKVService
        from revkv.product.http import create_app
        factory = lambda: NativeRevKVService.open(args.db, library_path=args.library.resolve(),
                                                 expected_patch_sha256=args.patch_sha256)
        app = create_app(service_factory=factory)
        uvicorn.run(app, host='127.0.0.1', port=args.port)
    else:
        parsed = urlsplit(args.url)
        if (parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}
                or parsed.port is None or parsed.username or parsed.password
                or parsed.query or parsed.fragment or parsed.path.rstrip('/')):
            parser.error('--url must be an explicit HTTP loopback origin with a port')
        url = args.url.rstrip('/') + '/api/v1/' + args.operation
        body = json.loads(args.body)
        if not isinstance(body, dict):
            parser.error('--body must be a JSON object')
        request = urllib.request.Request(url, None if args.operation == 'health' else json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=30) as response:
            print(json.dumps(json.load(response), ensure_ascii=False))


if __name__ == '__main__':
    main()
