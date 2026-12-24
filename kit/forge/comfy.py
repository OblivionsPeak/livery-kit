"""Local FLUX.2 Klein through a private, loopback-only ComfyUI that lives for one session (several jobs, one
model load), then is killed so the GPU is free again. No external API, no custom nodes."""
import json, os, socket, subprocess, tempfile, time
from pathlib import Path
from urllib import request, error
from PIL import Image
from ..flux import comfy, klein


def edit_graph(text, names, w, h, seed, steps=4, denoise=None, mask=None, init=None):
    """klein text->image graph plus one ReferenceLatent per input image (image 1 = car, image 2.. = style).
    denoise < 1 starts from image 1 part-way through the schedule, so its layout is kept."""
    g = klein(text, w, h, seed, "forge", steps)
    pos, neg = ["4", 0], ["5", 0]; k = 30
    for nm in names:
        a, b, c, d = map(str, range(k, k + 4))
        g[a] = {"class_type": "LoadImage", "inputs": {"image": nm}}
        g[b] = {"class_type": "VAEEncode", "inputs": {"pixels": [a, 0], "vae": ["3", 0]}}
        g[c] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos, "latent": [b, 0]}}
        g[d] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg, "latent": [b, 0]}}
        pos, neg = [c, 0], [d, 0]; k += 4
    g["6"]["inputs"].update(positive=pos, negative=neg)
    src = ["31", 0]                       # latent to start from: image 1, or a separate init picture
    if init:
        g["52"] = {"class_type": "LoadImage", "inputs": {"image": init}}
        g["53"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["52", 0], "vae": ["3", 0]}}
        src = ["53", 0]
    if mask:     # regenerate only inside the mask (white); everything else is kept from the start latent
        g["50"] = {"class_type": "LoadImageMask", "inputs": {"image": mask, "channel": "red"}}
        g["51"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": src, "mask": ["50", 0]}}
        g["11"]["inputs"]["latent_image"] = ["51", 0]
    if denoise:
        g["9"]["inputs"]["steps"] = max(steps, 8)
        g["40"] = {"class_type": "SplitSigmasDenoise", "inputs": {"sigmas": ["9", 0], "denoise": denoise}}
        g["11"]["inputs"].update(sigmas=["40", 1], latent_image=src if not mask else ["51", 0])
    return g


class Comfy:
    def __init__(self, log=print):
        self.log = log
        self.home, self.py = comfy()

    def __enter__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        self.tmp = tempfile.TemporaryDirectory(prefix="lk-forge-", ignore_cleanup_errors=True); self.dir = Path(self.tmp.name)
        self.logf = (self.dir / "run.log").open("wb")
        args = [str(self.py), "main.py", "--listen", "127.0.0.1", "--port", str(self.port), "--disable-auto-launch",
                "--disable-api-nodes", "--disable-all-custom-nodes", "--input-directory", str(self.dir),
                "--output-directory", str(self.dir), "--disable-metadata"]
        self.proc = subprocess.Popen(args, cwd=self.home, stdout=self.logf, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                     env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1"))
        self.http = request.build_opener(request.ProxyHandler({}))
        t = time.monotonic()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("ComfyUI exited: " + (self.dir / "run.log").read_text(errors="replace")[-800:])
            try:
                self.api("system_stats"); break
            except (error.URLError, TimeoutError, ConnectionError, OSError):
                if time.monotonic() - t > 180: raise TimeoutError("ComfyUI did not start.")
                time.sleep(1)
        self.n = 0
        return self

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            if os.name == "nt":
                subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"), "/PID", str(self.proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.proc.terminate()
            self.proc.wait(timeout=20)
        self.logf.close(); self.tmp.cleanup()

    def api(self, path, payload=None, timeout=10):
        data = json.dumps(payload).encode() if payload else None
        req = request.Request(f"http://127.0.0.1:{self.port}/" + path, data, {"Content-Type": "application/json"})
        try:
            with self.http.open(req, timeout=timeout) as r: return json.load(r)
        except error.HTTPError as e:
            raise RuntimeError(e.read(1400).decode(errors="replace")) from e

    def edit(self, text, images, seed, width=1920, denoise=None, steps=4, mask=None, init=None):
        """images: PIL reference images (first = the car picture to repaint). init: optional picture the latent starts
        from (with mask: only the white part is regenerated). Output has the size of init, else of image 1."""
        self.n += 1
        base = init if init is not None else images[0]
        w = width - width % 16; h = round(base.height * w / base.width / 16) * 16
        names = []
        for i, im in enumerate(images):
            nm = f"in{self.n}_{i}.png"
            im = im.convert("RGB")
            if i == 0: im = im.resize((w, h), Image.LANCZOS)
            else: im = im.copy(); im.thumbnail((1024, 1024))
            im.save(self.dir / nm); names.append(nm)
        iname = None
        if init is not None:
            iname = f"in{self.n}_init.png"; init.convert("RGB").resize((w, h), Image.LANCZOS).save(self.dir / iname)
        mname = None
        if mask is not None:
            mname = f"in{self.n}_mask.png"; mask.convert("L").resize((w, h), Image.NEAREST).convert("RGB").save(self.dir / mname)
        pid = self.api("prompt", {"prompt": edit_graph(text, names, w, h, seed, steps, denoise, mname, iname)})["prompt_id"]
        t = time.monotonic()
        while True:
            r = self.api("history/" + pid).get(pid)
            if r:
                if "13" not in r.get("outputs", {}):
                    raise RuntimeError(next((v.get("exception_message", "model error") for k, v in r["status"]["messages"] if "error" in k), "no image"))
                f = self.dir / r["outputs"]["13"]["images"][0]["filename"]
                with Image.open(f) as im:
                    return im.convert("RGB").resize(base.size, Image.LANCZOS)
            if time.monotonic() - t > 900: raise TimeoutError("generation timed out")
            time.sleep(.5)
