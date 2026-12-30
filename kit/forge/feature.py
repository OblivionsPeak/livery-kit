"""Feature artwork: "a roaring tiger graphic on each side". klein draws the figure alone on a plain backdrop, it is cut
out and laid on both sides in car space, facing forward on both sides."""
import hashlib, re
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from . import transfer as T, shapes as H

KIND = r"(?:artwork|graphic|illustration|mural|figure|drawing)"
WANT = re.compile(rf",?\s*(?:and |with )*(?:an? |the )?(?:(?:large|big|huge) )?(?P<a>(?:(?!\b(?:an?|the|with|and)\b)[^,;])+?) {KIND}s?(?: (?:along|on|across|over|down) (?:the |each |both )?(?:rear )?(?:sides?|flanks?))?(?=[,;.]|\s+and\s|\s*$)", re.I)
# "a gold stag head on each side" needs no word like graphic: a creature, or the head of anything
CREATURE = r"(?:(?:tiger|lion|lioness|panther|leopard|cheetah|jaguar|cougar|lynx|wolf|fox|bear|stag|deer|elk|moose|bull|bison|buffalo|ram|goat|horse|stallion|mustang|boar|rhino|elephant|gorilla|eagle|hawk|falcon|owl|raven|crow|phoenix|dragon|griffin|wyvern|cobra|viper|snake|serpent|shark|orca|barracuda|octopus|kraken|scorpion|crocodile|alligator|samurai|viking|spartan|knight|valkyrie|skull)(?: head)?|head|skull|face|portrait)"
BARE = re.compile(rf",?\s*(?:and |with )*(?:an? |the )?(?:(?:large|big|huge) )?(?P<a>(?:(?!\b(?:an?|the|with|and)\b)[^,;])*?\b{CREATURE}) (?:along|on|across|over|down) (?:the |each |both )?(?:rear )?(?:sides?|flanks?)", re.I)
# and so is "a <anything> on each side" that is no shape, part or finish: a list of creatures always leaks (rattlesnake, 2026-12-23)
SHAPE = (r"(?:(?:pin|racing |speed )?(?:stripe|streak|line|contour)|slash(?:e)?|band|bar|block|panel|chevron|arrow|triangle|diamond|square|hexagon|circle|dot|shape|wedge|swoosh|curve|wave|swirl|zig-?zag|shard|splash|splatter|spike|scallop|check(?:er)?|"
         r"pattern|texture|camo(?:uflage)?|fade|gradient|area|section|patch|strip|accent|detail|highlight|edge|outline|border|logo|number|name|text|letter(?:ing)?|word|sponsor|decal|sticker|badge|flag|roundel|mirror|sill|fender|door|colou?r|finish|"
         r"split|half|sweep|flash|dash|cut|angle|grid|mesh|honeycomb|plaid|tartan|tribal)(?:s|es)?")
ANY = re.compile(rf",?\s*(?:and |with )*\ban? (?:(?:large|big|huge) )?(?P<a>(?!(?:[^,;]*\s)?{SHAPE} (?:along|on|across|over|down)\b)(?:(?!\b(?:an?|the|with|and)\b)[^,;])+?) on (?:the |each |both )(?:rear )?(?:sides?|flanks?)\b", re.I)
BACK = {"green": (0, 200, 60), "magenta": (230, 0, 200), "white": (250, 250, 250)}


def plan(brief):
    """(brief without the artwork, [subject]). Needs a word like graphic, or a creature: "a white slash along each side" is none."""
    m = WANT.search(brief) or BARE.search(brief) or ANY.search(brief)
    if not m: return brief, []
    rest = re.sub(r"\s{2,}", " ", brief[:m.start()] + brief[m.end():]).strip(" ,;"); return rest, [m["a"].strip()]


# what klein gets wrong when the body's colour pushes it to other colours: a panther on black came out a tiger
LOOKS = {"panther": "a black panther with plain solid black fur, no stripes and no spots, glowing yellow eyes and pale blue rim light", "leopard": "a leopard with golden fur and black rosettes, no stripes",
         "cheetah": "a cheetah with tan fur, small solid black spots and black tear lines", "lion": "a male lion with a full mane, no stripes", "raven": "a raven with glossy black feathers", "crow": "a crow with glossy black feathers",
         "rattlesnake": "a rattlesnake head with a broad triangular shape, keeled scales in a diamond pattern, slit pupils, open mouth with long curved fangs, no horns, no hood", "cobra": "a king cobra snake rearing up, its wide flat hood spread open behind the head, smooth small scales, open mouth with long fangs, no horns, no spikes, no crest", "dragon": "a fierce dragon with long curved horns, overlapping scales, a spiked crest and open jaws with long fangs, no fur, no ears", "stag": "a stag with tall branching antlers", "elk": "a bull elk with tall branching antlers",
         "orca": "a killer whale: glossy black head, a large white oval patch behind the small eye, white chin and throat, blunt rounded snout, open jaws with cone-shaped teeth", "shark": "a great white shark with a smooth cone-shaped snout, one tiny thin nostril slit low near the tip and no round hole in the snout, black eye, gill slits and open jaws with rows of triangular teeth",
         "eagle": "a bald eagle with white head feathers and a hooked yellow beak", "falcon": "a peregrine falcon with a dark hood, a dark stripe below the eye and a short hooked beak", "hawk": "a hawk with brown feathers and a short hooked beak",
         "owl": "an owl with a round face, large orange eyes and ear tufts", "phoenix": "a phoenix bird with a hooked beak and a crest of flame feathers", "bull": "a bull with thick forward-curving horns and a nose ring", "rhino": "a rhinoceros with one long horn and folded grey skin",
         "samurai": "a samurai wearing a horned kabuto helmet and a snarling mask", "viking skull": "a bare human skull with no beard and no skin, wearing a plain iron viking helmet with a nose guard, no horns", "viking": "a bearded viking wearing a plain iron helmet with a nose guard, no horns", "bat": "a bat, the flying animal, with a small furry body, large pointed ears and two wide leathery wings spread open", "spartan": "a spartan wearing a bronze helmet with a tall red crest", "knight": "a knight wearing a closed steel helmet with a plume"}


# no head and neck to show: a scorpion drawn as a portrait was a tangle (2026-12-23)
WHOLE = r"\b(?:scorpion|spider|tarantula|crab|lobster|octopus|squid|kraken|jellyfish|bee|wasp|hornet|beetle|mantis|butterfly|moth|dragonfly|bat|stingray|turtle)s?\b"
REARING = r"\bcobras?\b"          # its hood spreads below the head: drawn as a head it was a dragon every time (2026-12-26)


def whole(subject): return bool(re.search(f"{WHOLE}|{REARING}", subject, re.I))


# asked for big, or on the move: the whole animal along the side. A head alone was never "big" or "charging" (user, 2026-12-30)
BEAST = r"\b(?:tiger|lion|lioness|panther|leopard|cheetah|jaguar|cougar|lynx|wolf|fox|bear|stag|deer|elk|moose|bull|bison|buffalo|ram|goat|horse|stallion|mustang|boar|rhino|rhinoceros|elephant|gorilla|dragon|griffin|crocodile|alligator)s?\b"
MOVING = r"\b(?:charging|running|galloping|leaping|pouncing|sprinting|racing|stampeding|prowling|full[- ]body|whole)\b"
RUNS = ("the whole animal in side view charging at full speed to the left, big head lowered at the far left, long low body stretched out behind it to the right, more than twice as wide as tall, "
        "floating in empty air with nothing under it, no ground, no dust, true to life anatomy, brightly lit in its own colours, bold simple shapes, clear space around it. ")
TALL = .10          # car lengths of flank between the wheels: GT cars have .126 to .182, prototypes .057 to .075. There a whole dragon was a small lizard, a head reads better (2026-12-30)


def running(run, subject):
    """The pose for a whole animal, or None. A colour in its name is said again: a red dragon came out brown (2026-12-30)."""
    from .art import NAMES
    c = next((w for w in re.findall("[a-z]+", subject.lower()) if w in NAMES), None); t = RUNS if run else None
    return t.replace("in its own colours", f"in clear {c} from head to tail, with light {c} highlights and dark {c} shadows") if t and c else t


def big(brief):
    """Does the brief want its animal large or in motion? "a big tiger head" is still a head."""
    m = WANT.search(brief) or BARE.search(brief) or ANY.search(brief)
    return bool(m and re.search(BEAST, m["a"], re.I) and not re.search(r"\b(?:head|skull|face|portrait)\b", m["a"], re.I) and re.search(rf"\b(?:large|big|huge|giant)\b|{MOVING}", m[0], re.I))


# what a redraw is told about the drawing before it: the same words gave the same black hornet again (2026-12-24)
FIX = {"drawing too dark to read": "Painted mostly in bright saturated colours and light tones, solid black only in thin outlines. ",
       "artwork too small": "The figure is long and low, about twice as wide as tall, stretched forward to the left with everything behind the face streaming back to the right. "}


# "long and low, head to the left" bent whole creatures out of shape: hornets like beetles, an octopus with a beak. No one pose suits all (2026-12-26)
LIFE = "floating in empty air with nothing under it, true to life anatomy, every limb clearly separated, bold simple shapes, clear space around it. "
POSES = ("the whole creature in the classic pose it is best known for, instantly recognisable, facing left, " + LIFE, "the whole creature in a fierce attacking pose, three-quarter view facing left, " + LIFE,
         "the whole creature seen from directly above, head pointing left, all its limbs spread out evenly, " + LIFE)

# upright it filled a tenth of a Porsche's side (2026-12-26)
STRIKES = ("the head and the wide open hood only, three-quarter view facing left, mouth open to bite, the neck breaks up into sharp angular shards and speed slashes that trail far away to the right edge, about twice as wide as tall, clear space around it. ",
           "the snake striking forward to the left, head and spread hood at the left, its long body stretched out low behind it to the right in loose waves, about twice as wide as tall, no legs, " + LIFE,
           "the snake lunging to the left out of wide flat coils that lie to the right, spread hood, open mouth, about twice as wide as tall, no legs, " + LIFE)
WIDE = 1.25          # width by height a side needs: the flank is long and low


def look(subject):
    # a viking skull is no bearded viking
    v = next((v for k, v in LOOKS.items() if re.search(rf"\b{k}s?\b(?! skull)", subject, re.I)), ""); return f"{subject}, {v}" if v else subject


def prompt(subject, pal, back, faults=(), pose=None):
    """pose: one of POSES. Without it the words are those of 2026-12-23, which name the drawings of older liveries."""
    cols = ", ".join("#%02x%02x%02x" % tuple(int(x) for x in c) for c in pal); fix = "".join(FIX.get(k, "") for k in faults if not (pose and k == "artwork too small"))
    pose = pose or ("the whole creature seen from the side, head to the left, body long and low and about twice as wide as tall, every limb clearly separated, bold simple shapes, clear space around it. "
            if re.search(WHOLE, subject, re.I) else "huge close-up of only the head and neck in strict side profile facing left, the whole head in the picture with clear space around it, "
            "the neck breaks up into sharp angular shards and speed slashes that trail away to the right edge. ")
    return (f"{look(subject)}: {pose}{fix}"
            f"Bold professional race car wrap illustration, dramatic highlights and shadows, crisp ink linework, rich detail, colours that stand out on {cols}. "
            f"One single figure, isolated on a perfectly flat plain solid {back} background, no ground, no shadow, no text, no frame, no car.")


def cutout(im, back):
    """The figure as RGBA: the backdrop is what connects to the picture's border in its colour, plus closed-in pockets of it."""
    a = np.asarray(im.convert("RGB")); L = T.lab(a); edge = np.concatenate([L[:8].reshape(-1, 3), L[-8:].reshape(-1, 3), L[:, :8].reshape(-1, 3), L[:, -8:].reshape(-1, 3)])
    d = np.linalg.norm(L - np.median(edge, 0), axis=-1); bg = d < 26; cc, n = ndi.label(bg); rim = np.unique(np.r_[cc[0], cc[-1], cc[:, 0], cc[:, -1]]); size = np.bincount(cc.ravel(), minlength=n + 1)
    out = np.isin(cc, rim[rim > 0]) | (bg & (size[cc] > 400) & (back != "white")); fg = ndi.binary_opening(~out, iterations=2); cc, n = ndi.label(fg)
    if not n: raise RuntimeError("no figure in the artwork")
    s = np.bincount(cc.ravel())[1:]; fg = np.isin(cc, np.nonzero(s > .002 * s.max())[0] + 1)
    # trailing streaks thinner than a few pixels can't be seen on the car and take half its room: only their roots stay
    core = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    cc, n = ndi.label(core); s = np.bincount(cc.ravel())[1:]; core = np.isin(cc, np.nonzero(s > .03 * s.max())[0] + 1) if n else core
    if core.any(): fg &= ndi.distance_transform_edt(core == 0) < 24
    fg = ndi.binary_erosion(fg, iterations=1); alpha = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 1)
    i = ndi.distance_transform_edt(~ndi.binary_erosion(fg, iterations=2), return_distances=False, return_indices=True); rgb = a[i[0], i[1]]          # no backdrop tint on the rim
    if back in ("green", "magenta"):           # nor inside: the backdrop's hue shining through fur goes grey
        q = T.lab(rgb); c = np.hypot(q[..., 1], q[..., 2]); b = np.median(edge, 0); off = np.abs((np.degrees(np.arctan2(q[..., 2], q[..., 1]) - np.arctan2(b[2], b[1])) + 180) % 360 - 180)
        q[..., 1:] *= (1 - np.clip((38 - off) / 12, 0, 1) * np.clip((c - 6) / 8, 0, 1))[..., None]; rgb = np.clip(cv2.cvtColor(q[..., :3].astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(fg); return Image.fromarray(np.dstack([rgb, (alpha * 255).astype(np.uint8)])).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def versions(subject, pal, back, seed, faults=(), log=print, rounds=2, run=False):
    """The best of three drawings. More tries of the same words repeat the same mistake, so a whole creature gets three poses. If the best still
    isn't recognised, one more round. Without a vision model (pick.py): the first drawing."""
    from . import pick
    from .comfy import Comfy
    judge = pick.ready(); top = None
    for n in range(rounds if judge else 1):
        ask = [(prompt(subject, pal, back, faults, p), seed + 100 * n) for p in (STRIKES if re.search(REARING, subject, re.I) else POSES)] if whole(subject) and not run else [(prompt(subject, pal, back, faults, running(run, subject)), seed + 100 * n + 10 * k) for k in range(3)]
        log(f"drawing the artwork: {subject}" + (f", {len(ask)} versions" if judge else ""))
        with Comfy(log) as c: ims = [c.edit(t, [], s, width=1600, init=Image.new("RGB", (1600, 832), "white")) for t, s in ask[:None if judge else 1]]
        ims = ([top] if top else []) + ims
        if not judge: return ims[0]
        cuts = []
        for im in ims:
            try: cuts.append((im, cutout(im, back)))
            except RuntimeError: pass          # nothing on the backdrop
        if not cuts: top = ims[0]; continue
        cuts = [c for c in cuts if c[1].width >= WIDE * c[1].height] or cuts
        try: i, same = pick.best(subject, look(subject), [c for _, c in cuts], log)
        except (OSError, ValueError, KeyError) as e: log(f"  the vision model gave no answer ({e}): first drawing taken"); return cuts[0][0]
        finally: pick.release()
        top = cuts[i][0]
        if same: break
        log(f"  not recognised as {subject}" + (": drawing again" if n + 1 < rounds else ": kept as the best there is"))
    return top


def draw(subject, pal, P, seed=1, log=print, faults=(), run=False):
    """Cut-out artwork file for a subject (cached by what was asked). run: a whole animal along the side."""
    P_, far = T.lab(np.asarray(pal, np.uint8)[None])[0], {}
    for b, c in BACK.items(): far[b] = np.linalg.norm(P_ - T.lab(np.array([[c]], np.uint8))[0, 0], axis=1).min()
    back = max(("green", "magenta"), key=far.get); text = prompt(subject, pal, back, faults, running(run, subject)); f = P / f"feature_{hashlib.md5(f'{text}|{seed}'.encode()).hexdigest()[:12]}.png"
    if not f.is_file() and not f.with_suffix(".raw.png").is_file(): versions(subject, pal, back, seed, faults, log, run=run).save(f.with_suffix(".raw.png"))
    raw, cut = f.with_suffix(".raw.png"), f.with_suffix(".cut2.png")          # cut anew when the cutting changes, no redraw
    if raw.is_file():
        if not cut.is_file(): cutout(Image.open(raw), back).save(cut)
        return cut
    return f


HOLE = -8          # a port right behind an octopus's eye looked like a second eye (Porsche in sim, 2026-12-23)


LOW, FULL = .115, .13          # car lengths: a head lower than LOW is tried again up to FULL, as tall as the Corvette's wolf and tiger he races


LONG = (.30, .62); FACE = .3          # a whole animal: car lengths to try, and how much of it is its head


def stretch(im, room, trail, cell):
    """spot() for a whole animal along the side: its head on clear bodywork, the rest may run over the door, a vent or the wheel arch.
    A rear wheel took a rhino's belly and louvres a dragon's face with lower powers (2026-12-30)."""
    al = im[..., 3] / 255; h, w = al.shape; front = np.arange(w) < FACE * w; best = (-1,); room = np.where(room > 0, room, np.minimum(room, -.5)).astype(np.float32); trail = trail.astype(np.float32)
    for L in np.arange(*LONG, .01):
        k = L / w; size = (int(L / cell), max(int(h * k / cell), 1))
        if size[1] >= room.shape[0] or size[0] >= room.shape[1]: break
        a, b = (cv2.resize((al * i).astype(np.float32), size, interpolation=cv2.INTER_AREA) for i in (front, ~front)); on, off = cv2.matchTemplate(room, a, cv2.TM_CCORR) / a.sum(), cv2.matchTemplate(trail, b, cv2.TM_CCORR) / b.sum()
        m = np.clip(on, 0, 1) ** 4 * np.clip(off, 0, 1) ** 2 * L; y, x = np.unravel_index(m.argmax(), m.shape)
        if m[y, x] > max(best[0], 0): best = (m[y, x], k, x * cell, y * cell, on[y, x])
    return best[1:]


def spot(im, room, cell, whole=False):
    """Where and how big: (car lengths per picture px, front end, top end). The figure, its head above all, must land on
    bodywork seen squarely (room: 0..1 per cell of the side view), not on glass, wheels or thin air; then bigger is better.
    whole: a creature with no neck to trail off; the rear wheel cut an octopus in half beside an empty flank (Porsche in sim, 2026-12-23)."""
    al = im[..., 3] / 255; h, w = al.shape; col = np.arange(w)
    run = np.zeros(room.shape[1]); far = np.zeros(room.shape[1])          # the flank's height: the longest upright stretch of clear bodywork, per column
    for r in room > .3: run = (run + 1) * r; far = np.maximum(far, run)
    tall = np.clip(1.3 * np.percentile(far[far > 0], 85) * cell, .14, .18) if (far > 0).any() else .18          # a skull as tall as wide lost its crown and chin on the Cadillac (seen in sim 2026-12-23)
    room = np.where(room > 0, room, np.minimum(room, -1 if whole else -.5))          # off the flank costs: a bear's crown and a fox's ear folded over the shoulder and left scraps there (Cadillac in sim, 2026-12-23)
    def search(face, power, lo, hi, trail, clear=0.):
        best = (-1,); head, tail = (np.where(whole | (col < face * w), 10., 0.)[None] * al).astype(np.float32), (np.where(whole | (col < face * w), 0., 1.)[None] * al).astype(np.float32)
        for L in np.arange(lo, hi, .01):
            k = L / w; size = (max(int(L / cell), 1), max(int(h * k / cell), 1)); a, b = (cv2.resize(i, size, interpolation=cv2.INTER_AREA) for i in (head, tail))
            if a.shape[0] >= room.shape[0] or a.shape[1] >= room.shape[1]: continue
            on = cv2.matchTemplate(room.astype(np.float32), a, cv2.TM_CCORR); m = np.maximum((on + cv2.matchTemplate(trail.astype(np.float32), b, cv2.TM_CCORR)) / (a.sum() + b.sum()), 0) * (on >= clear * a.sum()); y, x = np.unravel_index(m.argmax(), m.shape); v = m[y, x] ** power * L
            if v > max(best[0], 0): best = (v, k, x * cell, y * cell, m[y, x])
        return best[1:]
    first = search(.55, 4, (.8 if whole else .65) * min(.24, tall * w / h), .70, room)          # smaller if it then fits better: a shark's nose ran onto the shoulder and bent up (Cadillac, 2026-12-23)
    if whole or not first or first[0] * h >= LOW: return first
    # a rhino with a long horn and long streaks came out low and small (Corvette, 2026-12-30): only the face needs clear bodywork, neck and streaks may run over a vent or off the flank
    more = search(.45, 3, first[0] * w, FULL * w / h + .005, np.where(room <= HOLE, .3, room), .9); return more or first


def outline(im, share=.022):
    """(picture with room round it, 0..1 rim): there the body colour comes back, so artwork stands clear of a stripe of its own colour.
    Hair tips and trails get none: it made them stubby fingers (tiger's mane, seen in sim 2026-12-23)."""
    r = int(share * im.shape[1]); im = np.pad(im, ((r, r), (r, r), (0, 0)))
    # bits that hang on nothing looked like dirt behind a shark's fin (Cadillac in sim, 2026-12-23): every one seen was under 1% of its figure
    cc, n = ndi.label(im[..., 3] > 0, np.ones((3, 3))); size = np.bincount(cc.ravel()); size[0] = 0; im[(cc > 0) & (size < .02 * size.max())[cc]] = 0
    rim = cv2.dilate(cv2.morphologyEx(im[..., 3], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(int(.045 * im.shape[1]), 7),) * 2)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r - 3,) * 2)) / 255
    # cut up by spikes it was torn flecks behind the figure: only its long runs stay (white bits behind a shark's gills, seen in sim 2026-12-23)
    cc, n = ndi.label((rim > .5) & (im[..., 3] < 128)); size = np.bincount(cc.ravel()); size[0] = 0; return im, np.where((cc > 0) & (size < .15 * size.max())[cc], 0, rim)


def ring(a, pal, base, more=()):
    """None, or the colour for an outline round artwork that is about as dark as the body: a navy orca on navy was hard to make out (2026-12-23)."""
    al = a[..., 3] > 200; edge = al & ~cv2.erode(al.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    if not edge.any(): return None
    L = lambda c: T.lab(np.asarray(c, np.uint8).reshape(1, -1, 3))[0, :, 0]; fig = np.median(L(a[..., :3][edge])); body = L([pal[base], *more])
    if np.abs(body - fig).min() >= 25: return None
    far = np.minimum(np.abs(L(pal) - fig), np.abs(L(pal)[:, None] - body[None]).min(1)); j = int(far.argmax())
    from .art import etched
    return [int(x) for x in pal[j]] if far[j] >= 25 else etched(pal[base])


def needed(rim, a, lb, pal):
    """The rim of a whole animal, only over paint close to its own colour: between a dragon's spikes it was white blobs on black (user, 2026-12-30)."""
    fig = np.median(T.lab(a[a[..., 3] > 200][None, ::7, :3].copy())[0], 0); close = np.linalg.norm(T.lab(np.asarray(pal, np.uint8)[None])[0] - fig, axis=1) < 30
    return (rim == 2) | (rim == 1) & close[np.maximum(lb, 0)]


def gaps(car, X, few=250):
    """(n,3) places on the car where some view shows no paint inside the bodywork: vents, windows, number panels, numbers. The template often has
    paint under them (a tiger lost its jaw in the Corvette's side vent, seen in sim 2026-12-23)."""
    from .sweep import all_views
    from . import views as V
    out = []
    for w in all_views(car).values():
        ys, xs = np.nonzero(w["mask"]); P = np.full(w["mask"].shape + (3,), np.nan, np.float32); P[ys, xs] = X[V.texel_index(w, ys, xs)]; know = np.isfinite(P[..., 0])
        cc, n = ndi.label(~cv2.morphologyEx(w["mask"].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)); size = np.bincount(cc.ravel(), minlength=n + 1); rim = np.unique(np.r_[cc[0], cc[-1], cc[:, 0], cc[:, -1]])
        for i, sl in enumerate(ndi.find_objects(cc), 1):
            if i in rim or not few < size[i] < .05 * len(ys): continue
            sl = tuple(slice(max(s.start - 6, 0), s.stop + 6) for s in sl); hole = cc[sl] == i; ring = (cv2.dilate(hole.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~hole & know[sl]
            if ring.sum() < 20: continue
            q = P[sl][ring]
            if np.ptp(np.percentile(q[:, 1], (10, 90))) > .06: continue          # its rim lies at different depths: a gap between parts, not a hole in one
            A = np.c_[np.argwhere(ring), np.ones(len(q))]; C = np.linalg.lstsq(A, q, rcond=None)[0]; out.append(np.c_[np.argwhere(hole), np.ones(hole.sum())] @ C)
    return np.vstack(out) if out else np.zeros((0, 3))


def visible(car, islands):
    """Texels some calibrated view shows as paint, or their twins: the template also has paint under the side glass."""
    from .sweep import all_views
    from . import views as V
    m = np.zeros(islands.shape, np.uint8)
    for w in all_views(car).values(): ys, xs = np.nonzero(w["mask"]); m[V.texel_index(w, ys, xs)] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); mir = T.mirror_fn(car, islands, twins=True)
    return (m > 0) | (mir(m.astype(np.int8), fill=0) > 0 if mir else False)


def solid(use, on, ok, islands):
    """The texels that carry the figure, without the pinholes the depth test leaves on curved bodywork."""
    M, O = np.zeros(islands.shape, bool), np.zeros(islands.shape, bool); M[ok] = use; O[ok] = on; k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    for i in np.unique(islands[M]):
        sl = ndi.find_objects((islands == i).astype(np.uint8))[0]; sl = tuple(slice(max(s.start - 24, 0), s.stop + 24) for s in sl); me = (islands[sl] == i) & O[sl]
        M[sl] |= ndi.binary_fill_holes(cv2.morphologyEx((M[sl] & me).astype(np.uint8), cv2.MORPH_CLOSE, k)) & me
    return M[ok]


def flank(car, X, islands):
    """Is there enough upright bodywork between the wheels for a whole animal?"""
    sh = H.Sheet(X, islands); p = sh.p; y = np.abs(p[:, 1]); m = visible(car, islands)[sh.ok] & (sh.n[:, 1] > .5) & (y > .72 * np.percentile(y, 98)) & (p[:, 0] > -.2) & (p[:, 0] < .15)
    z, b = p[m, 2], ((p[m, 0] + .2) / .35 * 12).astype(int); tall = [np.ptp(np.percentile(z[b == i], (3, 97))) for i in range(12) if (b == i).sum() > 50]
    return bool(tall) and bool(np.median(tall) > TALL)


def lonely(sh, use, near=.03, few=300):
    """Panels that would carry the figure with nothing like them on the other side: an inner wall measured in the wrong place."""
    from scipy.spatial import cKDTree
    q = sh.p[use]; isl = sh.isl[use]; tree = cKDTree(q[::7]); out = []
    for i in np.unique(isl):
        a = q[isl == i]
        if len(a) > few and np.median(tree.query(a[:: max(len(a) // 400, 1)] * (1, -1, 1))[0]) > near: out.append(i)
    return out


def astray(p, isl, paired, W):
    """Panels without a partner on the other side that reach from the centre line to the flank: the fin's face, measured askew
    (a stray ear on the 963's fin, 2026-12-23). Side panels have a partner or stay on their side."""
    out = []
    for i in np.unique(isl):
        if i not in paired and np.ptp(np.percentile(y := np.abs(p[isl == i, 1]), (3, 97))) > .4 * W and np.percentile(y, 3) < .15 * W: out.append(i)
    return out


def scraps(on, X, islands, share=.04, gap=.02):
    """Small pieces of the artwork that don't touch the rest of it on the car: the wolf's nose tip carried on inside the Corvette's door vent (seen in
    sim 2026-12-23). A piece over a panel gap is as small but lies right beside the figure."""
    lab = np.zeros(on.shape, int); n = 0; bad = np.zeros(on.shape, bool); on = on & np.isfinite(X[..., 0])
    for i in np.unique(islands[on]): q, k = ndi.label(on & (islands == i)); lab[q > 0] = q[q > 0] + n; n += k
    if not n: return bad
    size = np.bincount(lab.ravel()); size[0] = 0; at = {i: X[sl][lab[sl] == i] for i, sl in enumerate(ndi.find_objects(lab), 1)}; big = {i for i in at if size[i] >= share * size.max()}
    for s in (-1, 1):
        mine = [i for i in at if np.sign(np.median(at[i][:, 1])) == s]; main = [at[i][::3] for i in mine if i in big]
        if not main: continue
        tree = cKDTree(np.vstack(main))
        for i in mine:
            if i not in big and np.median(tree.query(at[i])[0]) > gap: bad |= lab == i
    return bad


def wrap(png, car, X, islands, tilt=28, log=lambda m: None, whole=False, big=False):
    """(N,N,4) template picture of the artwork on both sides and the (N,N) rim round it. Laid on as seen from the side and a little above: over the
    unwrapped sheet a figure folded across the car's shoulder and was unreadable from anywhere."""
    sh = H.Sheet(X, islands); p = sh.p; y = np.abs(p[:, 1]); W = np.percentile(y, 98); c, s_ = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    im = np.asarray(Image.open(png).convert("RGBA")).astype(np.float32); im, rim = outline(im); h, w = im.shape[:2]
    q = p[:, 2] * c + (W - y) * s_; depth = y * c + p[:, 2] * s_
    # walls hidden behind other bodywork (the inside of a rear fender) stay plain
    gx, gq = np.clip(((p[:, 0] + .7) / .006).astype(int), 0, 255), np.clip((q / .006).astype(int), 0, 127); near = np.zeros((2, 256, 128)); side = (p[:, 1] > 0).astype(int)
    np.maximum.at(near, (side, gx, gq), depth); hidden = (depth < near[side, gx, gq] - .05) & ~sh.fin
    x0, q0, cell = p[:, 0].max(), q.max(), .004; shape = (int((q0 - q.min()) / cell) + 2, int((x0 - p[:, 0].min()) / cell) + 2); rooms, trails = [], []
    body = ~H.part(sh, "mirrors") & ~H.part(sh, "endplates"); good = ~hidden & body & visible(car, islands)[sh.ok] & (depth > near[side, gx, gq] - .02); face = np.clip((sh.n[:, 1] - .4) / .5, 0, 1) * np.where(y > .72 * W, 1, .5)          # the cabin's side is split by its window: the flanks first
             # a face on a flat top is only seen from above
    v = gaps(car, X); vq = v[:, 2] * c + (W - np.abs(v[:, 1])) * s_; void = np.zeros(shape, np.uint8); r_, c_ = ((q0 - vq) / cell).astype(int), ((x0 - v[:, 0]) / cell).astype(int); k_ = (np.abs(v[:, 1]) > .6 * W) & (r_ >= 0) & (r_ < shape[0]) & (c_ >= 0) & (c_ < shape[1])
    void[r_[k_], c_[k_]] = 1; void = cv2.morphologyEx(void, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0          # both sides are the same
    from .judge import boxes
    num = np.logical_or.reduce([b[sh.ok] for b in boxes(car, islands, X)] or [np.zeros(len(p), bool)]) & (y > .6 * W); plate = np.zeros(shape, np.uint8); plate[((q0 - q[num]) / cell).astype(int), ((x0 - p[num, 0]) / cell).astype(int)] = 1; void |= cv2.dilate(plate, np.ones((5, 5), np.uint8)) > 0          # the sim draws the race number there
    for f in (0, 1):
        m = good & (side == f); g = np.zeros(shape, np.float32); np.maximum.at(g, (((q0 - q[m]) / cell).astype(int), ((x0 - p[m, 0]) / cell).astype(int)), face[m]); g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3)))
        far = np.zeros(shape, np.float32); np.maximum.at(far, (((q0 - q[m]) / cell).astype(int), ((x0 - p[m, 0]) / cell).astype(int)), depth[m].astype(np.float32)); far = cv2.morphologyEx(far, cv2.MORPH_CLOSE, np.ones((3, 3)))
        step = cv2.dilate(far, np.ones((3, 3))) - cv2.erode(np.where(far > 0, far, 9), np.ones((3, 3))) > .03          # the bodywork steps in or out: a face laid across it falls apart
        trails.append((g > 0).astype(np.float32)); g = np.where(step & (far > 0), -.5, g); g[void] = HOLE; g[:, max(int((x0 + .33) / cell), 0):] = 0; rooms.append(g)          # never behind the rear wheel: a skull on the bumper's corner (2026-12-23)
    s, dx, dq, fit = (stretch(im, np.minimum(*rooms), np.minimum(*trails), cell) if big else ()) or spot(im, np.minimum(*rooms), cell, whole); u = (x0 - dx - p[:, 0]) / s; t = (q0 - dq - q) / s; log(f"artwork {s * w:.0%} of the car's length, {fit:.0%} on clear bodywork")
    on = lambda: body & (u >= 0) & (u < w - 1) & (t >= 0) & (t < h - 1)
    use = on() & ~hidden; mid = np.median(depth[use & good & (u < .6 * w)]); use &= depth > mid - .07          # what lies further in would show a second, torn copy from above
    mir = T.mirror_fn(car, islands); paired = np.unique(islands[mir(islands, fill=-1) > 0]) if mir else np.unique(sh.isl)
    use &= ~np.isin(sh.isl, lonely(sh, use) + astray(p, sh.isl, paired, W)); use = solid(use, on(), sh.ok, islands)
    im[..., :3] *= im[..., 3:] / 255; ys, xs = np.nonzero(sh.ok); mu, mt = np.full((2,) + X.shape[:2], -9, np.float32)
    mu[ys[use], xs[use]] = u[use]; mt[ys[use], xs[use]] = t[use]; out = cv2.remap(im, mu, mt, cv2.INTER_LINEAR, borderValue=0); al = out[..., 3:]
    rim = cv2.remap(rim, mu, mt, cv2.INTER_LINEAR, borderValue=0) > .5
    if big:          # the race number keeps its place clear, in the body's colour or on a panel (plates.py)
        from .plates import panel
        gap = np.max([panel(b, islands) for b in boxes(car, islands, X)] or [np.zeros(islands.shape)], 0); hid = (gap > 0) & (al[..., 0] > 0); al = al * (1 - gap)[..., None]
    gone = scraps((al[..., 0] > 60) | rim, X, islands); al = np.where(gone[..., None], 0, al); rim &= ~gone
    if big: rim = np.where(hid, 2, rim).astype(np.uint8)          # 2: the number's place, all in one colour
    return np.dstack([np.where(al > 0, out[..., :3] * 255 / np.maximum(al, 1), 0), al]).clip(0, 255).astype(np.uint8), rim
