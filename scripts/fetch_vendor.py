"""One-time download of three.js into web/vendor/ so the app works offline after."""
import urllib.request
from pathlib import Path

VERSION = "0.160.0"
FILES = {
    "three.module.js": f"https://unpkg.com/three@{VERSION}/build/three.module.js",
    "OrbitControls.js": f"https://unpkg.com/three@{VERSION}/examples/jsm/controls/OrbitControls.js",
}

if __name__ == "__main__":
    out_dir = Path("web/vendor")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = out_dir / name
        print(f"fetching {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"  {dest.stat().st_size} bytes")
    print("done")
