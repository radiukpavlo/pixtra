"""File-tree mock: PhysioNet-like Basic auth (Wget UA -> 401 challenge, others -> 403), an open CheXmask
project, open RSNA files, a Nextcloud share (legacy /public.php/webdav/ with token auth, and the unauthenticated
/nextcloud/public.php/dav/files/TOKEN123/ endpoint of Nextcloud 32), and the Kaggle download API with a Bearer
token. Serves sys.argv[1] on 127.0.0.1:80."""
import base64
import http.server
import pathlib
import sys
import urllib.parse

ROOT = pathlib.Path(sys.argv[1])
PHYSIONET = "Basic " + base64.b64encode(b"user:pa$$w0rd").decode()
SHARE = "Basic " + base64.b64encode(b"TOKEN123:none").decode()
PUBLIC_DAV = "/nextcloud/public.php/dav/files/TOKEN123/"   # served from public.php/webdav/, no credential
KAGGLE = "/api/v1/competitions/data/download/rsna-pneumonia-detection-challenge/"   # served from kaggle/
KAGGLE_AUTH = "Bearer KGAT_test123"
FLAKY = {"/rsna/map.json": 1}   # answer HTTP 429 to the first GET, as b2drop.bsc.es does above its connection limit


PUBLIC_DAV_FULL = "/nextcloud/public.php/dav/files/FULL123/"   # the original PadChest share, served from pcfull/


def fs_path(p):
    """Map a request path to a path under ROOT."""
    if p.startswith(PUBLIC_DAV):
        return "public.php/webdav/" + p[len(PUBLIC_DAV):]
    if p.startswith(PUBLIC_DAV_FULL):
        return "pcfull/" + p[len(PUBLIC_DAV_FULL):]
    if p.startswith(KAGGLE):
        return "kaggle/" + p[len(KAGGLE):]
    return p.lstrip("/")


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _status(self, code):
        self.send_response(code)
        if code == 401:
            self.send_header("WWW-Authenticate", 'Basic realm="mock"')
        self.send_header("Content-Length", "0"); self.end_headers()

    def _path(self):
        return urllib.parse.unquote(urllib.parse.urlparse(self.path).path)

    def _authorized(self, p):
        auth = self.headers.get("Authorization")
        if p.startswith("/files/") and not p.startswith("/files/chexmask-cxr-segmentation-data/"):
            if auth == PHYSIONET:
                return True
            self._status(401 if (auth or self.headers.get("User-Agent", "").startswith("Wget")) else 403); return False
        if p.startswith("/public.php/") and auth != SHARE:
            self._status(401); return False
        if p.startswith(KAGGLE) and auth != KAGGLE_AUTH:
            self._status(401); return False
        return True

    def _file(self, head):
        p = self._path()
        if not self._authorized(p):
            return
        if not head and FLAKY.get(p, 0) > 0:
            FLAKY[p] -= 1
            return self._status(429)
        f = ROOT / fs_path(p)
        if not f.is_file():
            return self._status(404)
        data = f.read_bytes()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
        if not head:
            self.wfile.write(data)

    def do_GET(self):
        self._file(False)

    def do_HEAD(self):
        self._file(True)

    def do_PROPFIND(self):
        p = self._path(); self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not self._authorized(p):
            return
        d = ROOT / fs_path(p)
        if not d.is_dir():
            return self._status(404)
        def entry(href, f):
            rt = "<d:resourcetype><d:collection/></d:resourcetype>" if f.is_dir() else "<d:resourcetype/>"
            ln = "" if f.is_dir() else f"<d:getcontentlength>{f.stat().st_size}</d:getcontentlength>"
            return (f"<d:response><d:href>{urllib.parse.quote(href)}</d:href><d:propstat><d:prop>{rt}{ln}</d:prop>"
                    "<d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>")
        base = p if p.endswith("/") else p + "/"
        parts = [entry(base, d)] + [entry(base + c.name + ("/" if c.is_dir() else ""), c) for c in sorted(d.iterdir())]
        body = ('<?xml version="1.0"?><d:multistatus xmlns:d="DAV:">' + "".join(parts) + "</d:multistatus>").encode()
        self.send_response(207); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


http.server.ThreadingHTTPServer(("127.0.0.1", 80), H).serve_forever()
