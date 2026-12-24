"""FLUX.2 Klein: the model graph, and where ComfyUI is on this computer."""
import json, os
from pathlib import Path


def comfy():
    """(folder with main.py, its python.exe). LIVERY_COMFY_HOME wins, then config.json "comfy_home", then the usual places. A normal install with its
    own venv and the Windows portable package both work."""
    from . import root
    cfg = Path(root()) / "config.json"; cfg = json.loads(cfg.read_text(encoding="utf-8")) if cfg.is_file() else {}
    told = os.environ.get("LIVERY_COMFY_HOME") or cfg.get("comfy_home")
    for base in [Path(told)] if told else [Path.home() / "ComfyUI", Path(root()) / "ComfyUI_windows_portable", Path.home() / "ComfyUI_windows_portable"]:
        for d in (base, base / "ComfyUI"):
            for py in (d / "venv/Scripts/python.exe", d / ".venv/Scripts/python.exe", d.parent / "python_embeded/python.exe"):
                if (d / "main.py").is_file() and py.is_file(): return d.resolve(), py.absolute()
    raise RuntimeError(f"ComfyUI not found{f' in {told}' if told else ''}. Run Check setup.bat to see how to install it or point to it.")


def klein(text,w,h,seed,prefix,steps=4):
    n=lambda c,**i:{"class_type":c,"inputs":i}
    return {"1":n("UNETLoader",unet_name="flux-2-klein-4b.safetensors",weight_dtype="default"),"2":n("CLIPLoader",clip_name="qwen_3_4b.safetensors",type="flux2",device="default"),"3":n("VAELoader",vae_name="flux2-vae.safetensors"),
    "4":n("CLIPTextEncode",clip=["2",0],text=text),"5":n("ConditioningZeroOut",conditioning=["4",0]),"6":n("CFGGuider",model=["1",0],positive=["4",0],negative=["5",0],cfg=1),"7":n("RandomNoise",noise_seed=seed),"8":n("KSamplerSelect",sampler_name="euler"),
    "9":n("Flux2Scheduler",steps=steps,width=w,height=h),"10":n("EmptyFlux2LatentImage",width=w,height=h,batch_size=1),"11":n("SamplerCustomAdvanced",noise=["7",0],guider=["6",0],sampler=["8",0],sigmas=["9",0],latent_image=["10",0]),
    "12":n("VAEDecode",samples=["11",0],vae=["3",0]),"13":n("SaveImage",images=["12",0],filename_prefix=prefix)}
