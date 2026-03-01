"""
Simple HTTP server for the EdgeSAM JS demo.

Serves the js_demo/ directory AND the weights/ directory
from the project root, with CORS headers so the browser
can fetch ONNX files.

Usage:
    cd /path/to/EdgeSAM
    python web_demo/js_demo/serve.py

Then open http://localhost:8000 in your browser.
"""

import http.server
import os
import sys

PORT = 8000

# Serve from the EdgeSAM project root so that
# both js_demo/ (at /web_demo/js_demo/) and
# weights/ (at /weights/) are accessible.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


class CORSHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler with CORS headers and the correct root directory."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()


def main():
    os.chdir(ROOT)
    with http.server.HTTPServer(('0.0.0.0', PORT), CORSHandler) as httpd:
        print(f'\n  SnapSell JS Demo Server')
        print(f'  ──────────────────────────')
        print(f'  Serving from: {ROOT}')
        print(f'  Open in browser: http://localhost:{PORT}/web_demo/js_demo/')
        print(f'  Press Ctrl+C to stop.\n')
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\nServer stopped.')
            sys.exit(0)


if __name__ == '__main__':
    main()
