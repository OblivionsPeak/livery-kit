"""Which of several drawings shows the subject best, by a local vision model in Ollama. Without Ollama or the model Forge works as before.
Measured on 43 drawings of known quality, 2026-12-26: side by side it chose right 17 times of 18, and naming a drawing blind found 6 of 12 bad
ones and doubted 1 of 31 good ones. Asked "is this right?" or given a checklist of body parts it is useless, so it is never asked that."""
import base64, io, itertools, json, time
from urllib import request
from PIL import Image

MODEL = "qwen3-vl:8b"; URL = "http://127.0.0.1:11434/api/"          # this computer only


def call(path, data=None, timeout=5):
    req = request.Request(URL + path, json.dumps(data).encode() if data else None, {"Content-Type": "application/json"})
    with request.build_opener(request.ProxyHandler({})).open(req, timeout=timeout) as r: return json.load(r)


def ready():
    try: return any(m["name"] == MODEL for m in call("tags")["models"])
    except (OSError, ValueError, KeyError): return False


def ask(text, key, kind, images=()):
    """One answer. The empty think block skips its reasoning, which took ten times as long and chose worse."""
    d = {"model": MODEL, "stream": False, "keep_alive": "1m", "options": {"temperature": 0, "seed": 1, "num_predict": 60, "num_ctx": 4096}, "format": {"type": "object", "properties": {key: kind}, "required": [key]},
         "messages": [{"role": "user", "content": text, "images": list(images)}, {"role": "assistant", "content": "<think>\n\n</think>\n\n"}]}
    return json.loads(call("chat", d, 180)["message"]["content"])[key]


def picture(im):
    im = im.convert("RGBA"); im.thumbnail((760, 560)); b = Image.new("RGBA", (im.width + 60, im.height + 60), (150, 155, 165, 255)); b.alpha_composite(im, (30, 30))
    o = io.BytesIO(); b.convert("RGB").save(o, "PNG"); return base64.b64encode(o.getvalue()).decode()


def named(subject, picture_):
    """(what the model calls the drawing when nobody tells it, whether that is the subject)."""
    seen = ask("Name the creature or character in this drawing in 1 to 3 words.", "name", {"type": "string"}, [picture_])
    return seen, bool(ask(f"A drawing was ordered of: {subject}. Someone who saw it called it: {seen}. Is that the same kind of creature or character, or a close everyday name for it?", "same", {"type": "boolean"}))


def best(subject, look, ims, log=print):
    """(index of the best drawing, whether it is recognised as the subject). Every pair is asked both ways round, so the order can't decide."""
    ps = [picture(i) for i in ims]; won = [0] * len(ps)
    for a, b in itertools.permutations(range(len(ps)), 2):
        n = ask(f"Two drawings for a race car were made of {look}. Which one shows it better: right animal, right body parts in the right places, easy to recognise from far away? Answer 1 for the first picture or 2 for the second.",
                "better", {"type": "integer", "enum": [1, 2]}, [ps[a], ps[b]]); won[a if n == 1 else b] += 1
    i = max(range(len(ps)), key=lambda k: (won[k], -k)); seen, same = named(subject, ps[i])
    log(f"  drawing {i + 1} of {len(ps)} chosen (won {won[i]} of {2 * (len(ps) - 1)}); seen as: {seen}"); return i, same


def release(wait=20):
    """Gives the graphics card back and waits until it is: with both models loaded a 32 GB PC ran out of memory (2026-12-26)."""
    try:
        call("generate", {"model": MODEL, "keep_alive": 0}, 30); t = time.monotonic()
        while any(m["name"] == MODEL for m in call("ps")["models"]) and time.monotonic() - t < wait: time.sleep(.3)
    except (OSError, ValueError, KeyError): pass
