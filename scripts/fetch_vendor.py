"""One-time download of three.js into web/vendor/ so the app works offline after.

The examples/jsm post-processing modules import each other by relative path
(``../shaders/CopyShader.js``), so they have to keep their directory layout --
only the two originals stay flat at the vendor root.
"""
import urllib.request
from pathlib import Path

VERSION = "0.160.0"
BASE = f"https://unpkg.com/three@{VERSION}"

FILES = {
    "three.module.js": f"{BASE}/build/three.module.js",
    "OrbitControls.js": f"{BASE}/examples/jsm/controls/OrbitControls.js",
}
# bloom chain -- layout must match the upstream relative imports
for _name in (
    "postprocessing/EffectComposer.js",
    "postprocessing/Pass.js",
    "postprocessing/RenderPass.js",
    "postprocessing/ShaderPass.js",
    "postprocessing/MaskPass.js",
    "postprocessing/UnrealBloomPass.js",
    "postprocessing/OutputPass.js",
    "shaders/CopyShader.js",
    "shaders/LuminosityHighPassShader.js",
    "shaders/OutputShader.js",
):
    FILES[_name] = f"{BASE}/examples/jsm/{_name}"

if __name__ == "__main__":
    out_dir = Path("web/vendor")
    for name, url in FILES.items():
        dest = out_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetching {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"  {dest.stat().st_size} bytes")
    print("done")
