"""Mock of the three download behaviours: open files, PhysioNet-like Basic auth (403 without credentials),
and a Nextcloud public WebDAV share (PROPFIND + GET with token auth). Port 80, host 127.0.0.1."""
import base64
import http.server
import urllib.parse

FILES = {
    "/open/a.bin": b"A" * 1000,
    "/open/c.bin": b"C" * 3000,
    "/auth/b.bin": b"B" * 2000,
    "/public.php/webdav/grounded_reports_20240819.json": b'{"x": 1}',
    "/public.php/webdav/master_table.csv.zip": b"PK-fake",
    "/public.php/webdav/Padchest_GR_files/PadChest_GR.zip.001": b"1" * 500,
    "/public.php/webdav/Padchest_GR_files/PadChest_GR.zip.002": b"2" * 500,
    "/public.php/webdav/PadChest_GR_progression_prior_studies/prior.zip.001": b"P" * 100,
}
DIRS = {"/public.php/webdav/": ["grounded_reports_20240819.json", "master_table.csv.zip", "Padchest_GR_files/",
                                "PadChest_GR_progression_prior_studies/"],
        "/public.php/webdav/Padchest_GR_files/": ["PadChest_GR.zip.001", "PadChest_GR.zip.002"],
        "/public.php/webdav/PadChest_GR_progression_prior_studies/": ["prior.zip.001"]}
PHYSIONET = "Basic " + base64.b64encode(b"user:pa$$w0rd").decode()
SHARE = "Basic " + base64.b64encode(b"TOKEN123:none").decode()


def entry(href, is_dir, size=None):
    rt = "<d:resourcetype><d:collection/></d:resourcetype>" if is_dir else "<d:resourcetype/>"
    ln = "" if is_dir else f"<d:getcontentlength>{size}</d:getcontentlength>"
    return (f"<d:response><d:href>{urllib.parse.quote(href)}</d:href><d:propstat><d:prop>{rt}{ln}"
            f"<d:getetag>\"e\"</d:getetag></d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>")


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _deny(self, code):
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        p = urllib.parse.unquote(self.path)
        auth = self.headers.get("Authorization")
        if p.startswith("/auth/") and auth != PHYSIONET:
            return self._deny(403)
        if p.startswith("/public.php/") and auth != SHARE:
            return self._deny(401)
        body = FILES.get(p)
        if body is None:
            return self._deny(404)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PROPFIND(self):
        p = urllib.parse.unquote(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        if self.headers.get("Authorization") != SHARE:
            return self._deny(401)
        if p not in DIRS:
            return self._deny(404)
        parts = [entry(p, True)]
        for name in DIRS[p]:
            full = p + name
            parts.append(entry(full, True) if name.endswith("/") else entry(full, False, len(FILES[full])))
        body = ('<?xml version="1.0"?><d:multistatus xmlns:d="DAV:">' + "".join(parts) + "</d:multistatus>").encode()
        self.send_response(207)
        self.send_header("Content-Type", "application/xml")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


http.server.ThreadingHTTPServer(("127.0.0.1", 80), H).serve_forever()
