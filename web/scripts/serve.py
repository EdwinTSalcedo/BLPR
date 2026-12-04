#!/usr/bin/env python3
"""Local static preview with byte ranges for seeking in MP4 videos.

Uses only Python's standard library. This is a development helper, not a
production server or a website runtime dependency.
"""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re


class RangeHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def send_head(self):
        # send_head is shared by GET and HEAD; HEAD never calls copyfile.
        self._remaining = None
        value = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        # A conditional range can safely fall back to the complete response.
        if not value or self.headers.get("If-Range") or not path.is_file():
            return super().send_head()
        try:
            source = path.open("rb")
        except OSError:
            return super().send_head()
        info = os.fstat(source.fileno())
        size = info.st_size
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", value.strip())
        start, end = 0, -1
        if match and size:
            first, last = match.groups()
            if first:
                start = int(first)
                end = min(int(last), size - 1) if last else size - 1
            elif last and int(last) > 0:
                start, end = max(0, size - int(last)), size - 1
        if start >= size or end < start:
            source.close()
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        self._remaining = end - start + 1
        source.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self._remaining))
        self.send_header("Last-Modified", self.date_time_string(info.st_mtime))
        self.end_headers()
        return source

    def copyfile(self, source, outputfile):
        if self._remaining is None:
            return super().copyfile(source, outputfile)
        remaining = self._remaining
        while remaining:
            chunk = source.read(min(64 * 1024, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)


class PreviewServer(ThreadingHTTPServer):
    request_queue_size = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--directory", type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_dir():
        parser.error("--directory must name an existing directory")
    handler = partial(RangeHandler, directory=str(directory))
    with PreviewServer(("127.0.0.1", args.port), handler) as server:
        print(f"BLPR preview: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
