"""Download the on-device wake-word engine for hands-free mode ("Hey WardGuard").

Fetches two files into app/static/vendor/ (both gitignored, about 47 MB in total):
  * vosk.js: vosk-browser 0.0.8 (Apache-2.0), offline Kaldi speech recognition compiled to WebAssembly
  * vosk-model-small-en-us-0.15.tar.gz: the small English acoustic model (Apache-2.0)

Both are checked against pinned SHA-256 hashes. The Docker build runs this script; if the download
fails, the build still succeeds and the app shows "Hands-free unavailable" instead.

Run it by hand for local development outside Docker:  python scripts/fetch_wakeword.py
"""
from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / "app" / "static" / "vendor"

VOSK_TGZ = ("https://registry.npmjs.org/vosk-browser/-/vosk-browser-0.0.8.tgz",
            "fd16fc7e64c935d7a79cf07c8f67d84232b6485376a59144af8a234979a9a4b4")
VOSK_JS_SHA = "29504515526e974f4cb053cf08811c4de5fb2a74007c0a5a957db50eaa8d5d0c"
MODEL = ("https://ccoreilly.github.io/vosk-browser/models/vosk-model-small-en-us-0.15.tar.gz",
         "f0b24bb92a48ca575b6a96500d6b543f0f079c573dfe85bbe16001fc0404e1d8")
MODEL_NAME = "vosk-model-small-en-us-0.15.tar.gz"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(url: str, sha: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "wardguard-build"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if _sha(data) != sha:
        raise RuntimeError(f"checksum mismatch for {url}")
    return data


def main() -> int:
    VENDOR.mkdir(parents=True, exist_ok=True)
    js, model = VENDOR / "vosk.js", VENDOR / MODEL_NAME
    try:
        if not (js.exists() and _sha(js.read_bytes()) == VOSK_JS_SHA):
            with tarfile.open(fileobj=io.BytesIO(_get(*VOSK_TGZ)), mode="r:gz") as t:
                data = t.extractfile("package/dist/vosk.js").read()
            if _sha(data) != VOSK_JS_SHA:
                raise RuntimeError("checksum mismatch for vosk.js")
            js.write_bytes(data)
        if not (model.exists() and _sha(model.read_bytes()) == MODEL[1]):
            model.write_bytes(_get(*MODEL))
    except Exception as e:  # never fail the build: hands-free just reports itself unavailable
        print(f"[wakeword] download failed, hands-free mode will be unavailable: {e}", file=sys.stderr)
        return 0
    print(f"[wakeword] ready in {VENDOR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
