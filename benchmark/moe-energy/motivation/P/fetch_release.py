"""Download the pinned PyPI artifacts and verify their published digests."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import urllib.request as u


def fetch(a):
    path = Path("vendor",a["filename"])
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==a["digests"]["sha256"]:
        return
    def piece(offset):
        end=min(offset+512*1024,a["size"])-1
        req=u.Request(a["url"],headers={"Range":f"bytes={offset}-{end}"})
        for attempt in range(3):
            try:
                with u.urlopen(req,timeout=45) as f:
                    assert f.status==206 and f.headers["Content-Range"].startswith(f"bytes {offset}-{end}/")
                    return f.read()
            except Exception:
                if attempt==2: raise
    with cf.ThreadPoolExecutor(12) as pool:
        data=b"".join(pool.map(piece,range(0,a["size"],512*1024)))
    assert hashlib.sha256(data).hexdigest()==a["digests"]["sha256"]
    tmp=path.with_suffix(".verified");tmp.write_bytes(data);tmp.replace(path)
    print("Verified",path,flush=True)


if __name__=="__main__":
    info=json.load(u.urlopen("https://pypi.org/pypi/lmcache/0.5.8/json",timeout=30))
    for a in info["urls"]:
        if a["filename"].endswith(".tar.gz") or ("cp310-cp310" in a["filename"] and "x86_64" in a["filename"]):
            fetch(a)
