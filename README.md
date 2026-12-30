# Livery Kit: Forge

Type a sentence, get a finished iRacing paint. Forge runs on your own PC: no account, no subscription, nothing uploaded.

![Four liveries Forge made](docs/examples.jpg)

*Each of these came from one sentence, such as "navy blue body with orange and white accents". These are Forge's own previews; the sim lights them a little differently.*

You describe the car. Forge picks a layout from the car's own iRacing template, draws the artwork with a local AI model
(FLUX.2 Klein), wraps it onto the paint sheet, checks its own work and revises it once if something is wrong.
Then it puts the paint on your car, or hands you the two files for Trading Paints.

## What you need

| | Tested on | Notes |
|---|---|---|
| Windows | Windows 11 | Windows only |
| Graphics card | NVIDIA RTX 5070, 12 GB | NVIDIA only. Cards with less than 12 GB are untested and may be slow or run out of memory |
| RAM | 32 GB, with at least 7 GB free | Close games, browsers and iRacing sessions while it draws. 16 GB is untested |
| Disk | About 30 GB free | 18 GB of downloads, plus room to unpack them. An SSD helps |
| Python | 3.12 or newer | From [python.org](https://www.python.org/downloads/). Tick "Add python.exe to PATH" |
| Driver | A current NVIDIA driver | |
| iRacing | Any membership with the car | |

No special Windows or NVIDIA settings are needed. Taking screenshots of a new car needs an unobstructed iRacing window; see
[Adding a car](docs/adding-a-car.md).

A livery takes one to three minutes on the test PC, the longer end when Forge revises its first try. One made only of a body colour, shapes and fades takes about 20 seconds.

## Install

1. Press **Code > Download ZIP** above and unzip it somewhere you can write to, such as `Documents`. Not `Program Files`.
2. Double-click **Setup.bat**. It makes a Python environment inside this folder, lists what it wants to download, and asks first.
3. When it says **Ready**, double-click **Forge.bat**.

If a download is interrupted, run `Setup.bat` again: it carries on where it stopped. **Check setup.bat** shows what is
ready and what is missing at any time, and changes nothing.

### The model files

`Setup.bat` fetches these and checks each one arrived whole. To do it by hand, put them in these folders inside ComfyUI:

| File | Size | Folder | From |
|---|---|---|---|
| `flux-2-klein-4b.safetensors` | 7.8 GB | `models/diffusion_models` | [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/flux-2-klein-4b.safetensors) |
| `qwen_3_4b.safetensors` | 8.0 GB | `models/text_encoders` | [Comfy-Org](https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors) |
| `flux2-vae.safetensors` | 0.3 GB | `models/vae` | [Comfy-Org](https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors) |

They run in [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (2 GB, the Windows portable package). FLUX.2 Klein 4B is published
under the Apache 2.0 licence. No Hugging Face login is needed.

**Already have ComfyUI?** Answer `n` to the download, then run this in the folder and start `Setup.bat` again. It fetches only the models you lack:

```
.venv\Scripts\python.exe -m kit.setup --comfy "D:\path\to\ComfyUI"
```

The portable package and a normal install with its own `venv` both work. The ComfyUI Desktop app does not.

### Better animals (optional)

Forge can draw three versions of an animal or character and let a second model pick the best one. Install [Ollama](https://ollama.com),
then run this once (6 GB):

```
ollama pull qwen3-vl:8b
```

Forge finds it by itself. It runs on your PC and adds about a minute per animal. Without it, Forge uses its first drawing.

## Set up a car (once)

In Forge, press **Cars...** and type your iRacing customer ID (the number in `car_123456.tga`). Then, for each car you want:

1. **Template.** In iRacing open the Paint Shop on that car, press **Download Template** and unzip it.
   In Forge pick the car, press **Set up from template...** and choose the `.psd`.
2. **Screenshots.** These cars come with theirs, so there is nothing to do:

| Car | Screenshots |
|---|---|
| Porsche 963 GTP | included |
| Cadillac V-Series.R GTP | included |
| Dallara P217 LMP2 | included |
| Chevrolet Corvette Z06 GT3.R | included |
| BMW M4 GT4 EVO | included |
| Lamborghini Temerario GT3 | included |
| Aston Martin Valkyrie GTP | included |
| Caterham Seven 420R | included |
| any other car | **needed**: use **Add a new car...** first |

Taking them is about five minutes and four presses of F9. [Adding a car](docs/adding-a-car.md) walks through it, and shows how to share the result so the next person can skip it.

## Make a livery

1. Pick the car and type a brief: `navy blue body with orange and white accents`, or
   `white, red and navy, a bald eagle head on each side`.
2. Press **Design it for me**.
3. Look at the board. Click any patch of the car to recolour it, add a fade, change its finish or replace the artwork.
4. Press **Put it on my car**. Whatever paint was there is saved in `backups` first.
5. For Trading Paints: load the car in iRacing once, then press **Trading Paints files**. You get the paint (`.tga`) and
   the spec map (`.mip`, which iRacing makes itself).

Things a brief understands:

- **Colours** by name, main colour first. "gold trim", "orange accents".
- **Artwork**: "a roaring tiger on each side", "a shark". Say "big", "charging" or "running" and a four-legged animal or a dragon is drawn whole along the side,
  on cars with tall sides (GT cars). Low prototypes get its head.
- **Shapes and patterns**: "two cream stripes along the sides", "a navy stripe down the middle", chevrons, a two-tone split, tiger stripes, camouflage,
  honeycomb, veins, lightning, hot rod flames. "A gold pattern over the top" leaves the choice to Forge.
- **Themes**: "rat rod", "hot rod", "barn find", "muscle car", "british racing", "classic rally", "low rider", "stealth", "cyberpunk", "synthwave", "steampunk",
  "post-apocalyptic", "warbird". Your own words win: "black rat rod with blue flames". The book is `kit/forge/themes.py`, one line a theme.
- **Finishes**: gloss, satin, matte, metallic, chrome.
- **Fades and textures**: "black fading into purple", carbon, contour lines, speed streaks, "worn".
- **Layout**: "layout 7" picks one of the template's own patterns; "plain" uses none.

**Generate concepts** is the hands-on route: it shows several, and you choose which to build. It also takes a reference picture.

## What it does not do well

- Without the better animals step above it cannot tell whether an animal looks right. It redraws artwork that is too dark or too small, but a hornet may still look like a beetle. Click the car, then **Side artwork > Draw again**.
- Artwork that crosses a panel gap can be a little out of line there.
- The race number is drawn by iRacing. Forge leaves room for it in the artwork and puts a panel under it where the paint would hide it, but look at it in the sim.
- Dark animals can get lost where they cross dark paint, and a horn or snout that lands on a vent is broken up by it.
- Lightning and veins cover the whole car, even when the brief says "down the sides".
- No sponsor logos. Add those in your paint program: the finished sheet is `liveries/<car>/<name>/out/car.tga`.

## Updates

When Forge opens it asks GitHub whether there is a newer version. If there is, an **Update Forge** button appears at the top left: press it, and
Forge downloads what changed, checks it, installs it and restarts. Nothing is installed until you press it, and nothing about you is sent.

Your liveries, settings, templates and own screenshots are kept. A car whose screenshots you took or changed yourself is left as it is.
The files that were replaced are in `.update/old` until the next update. If you use `git clone`, update with `git pull` instead.

## When something goes wrong

| It says | Do this |
|---|---|
| ComfyUI not found | Run `Setup.bat`, or point to yours with `--comfy` (above) |
| ComfyUI exited, or out of memory | Close other programs, above all games and browsers, and try again |
| needs its iRacing template | **Cars... > Set up from template...** |
| no screenshot from straight above | Take the screenshots again and start with the overhead angle |
| The paint does not change in iRacing | Quit Trading Paints: it manages the same folder. Then reload the car |

## For developers

`python -m kit.forge auto <car> <livery> "<brief>"` does the same without the window. Run the tests with `python -m unittest`. `kit/forge` is
the generator, `kit/engine.py` builds the sheet from a recipe, and `tools/studio_capture.py` takes the screenshots.

## Licence and credits

The code is under the [MIT licence](LICENSE). ComfyUI and the model files are separate projects under their own licences and are downloaded, not included.

Not affiliated with or endorsed by iRacing, Trading Paints or any car maker. iRacing's paint templates are not included: you download
them from your own iRacing account, and what is copied out of them stays in `cars/<car>/local` on your PC. Do not share that part.
The included screenshots show only the grey car, and are there to measure where each part of the sheet lands.
You are responsible for what you put on a car: respect trademarks, other people's artwork and iRacing's rules.
