"""Start the pinned local server, run stage 2, then release the GPU."""
import hashlib, subprocess, time, sys
from urllib.request import urlopen
from pathlib import Path
from stage2 import MODELS
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--size", choices=MODELS, default="7b")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
large = args.size == "14b"
MODEL = MODELS[args.size]
root = Path(__file__).resolve().parent
rt = root/".runtime"
model = rt/("model14.gguf" if large else "model.gguf")
expected = ("c1e659736d89ac1065fb495330fb824d94001974a4bfa78e7270e43476a8d940" if large
            else "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c")
with model.open("rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest() != expected:
        raise ValueError("Qwen weight checksum mismatch")
with (rt/f"server-{args.size}.log").open("w") as log:
    server = subprocess.Popen([str(rt/"bin"/"llama-server.exe"),"-m",model.name,"-a",MODEL,
        "-ngl","21" if large else "99","-np","4","-c","3072" if large else "8192",
        *(["-t","8","-tb","8","-ub","128","-b","512"] if large else []),
        "--host","127.0.0.1","--port","8093"],
        cwd=rt,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError(f"Server exited. Check .runtime/server-{args.size}.log")
            try:
                with urlopen("http://127.0.0.1:8093/health",timeout=2) as res:
                    if res.status==200: break
            except OSError: pass
            time.sleep(1)
        else: raise TimeoutError("Model startup timed out")
        subprocess.run([sys.executable,str(root/"stage2.py"),"--run","--endpoint","http://127.0.0.1:8093/v1/chat/completions",*sys.argv[1:]],check=True)
    finally:
        server.terminate()
        server.wait()


