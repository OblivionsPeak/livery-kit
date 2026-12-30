"""Theme book: what a rat rod or a hot rod means, in words the rest of Forge can draw. klein alone made camouflage of
"rat rod with flames" (Caterham, 2026-12-27). The user's own words win: a colour, shape or finish they name replaces the theme's.
A new theme is one line here. Only styles, never one particular car's livery."""
import re
from . import art as A

# words -> (body, shape, rest)
BOOK = [(re.compile(rf"\b(?:{w})\b", re.I), body, shape, rest) for w, body, shape, rest in (
    (r"rat[ -]?rods?", "matte grey", "flames down the sides", "heavily worn"),
    (r"hot[ -]?rods?(?! flames?)", "gloss black", "flames down the sides", ""),
    (r"barn[ -]?finds?", "sky blue", "", "heavily worn"),
    (r"(?:classic |american |vintage )*muscle(?: cars?)?", "orange", "two black stripes down the middle", ""),
    (r"british racing(?: green)?|(?:vintage|classic|old[ -]school) (?:grand prix|racers?|race ?cars?|racing)", "dark green", "a cream stripe down the middle", ""),
    (r"(?:classic|vintage|retro) rally(?: cars?)?", "white", "red stripes along the sides", ""),
    (r"low[ -]?riders?|candy paint", "metallic purple", "gold veins", ""),
    (r"murdered[ -]out|blacked[ -]out|stealth", "matte black", "a dark grey slash along the sides", ""),
    (r"cyberpunk", "black", "neon pink honeycomb", ""),
    (r"synthwave|vaporwave|outrun", "deep purple", "", "fading into pink"),
    (r"steampunk", "bronze", "", "lightly worn"),
    (r"post[ -]?apocalyptic|apocalypse|wasteland|mad max", "sand", "", "heavily worn"),
    (r"war[ -]?birds?|fighter planes?", "olive", "", "lightly worn"))]
_STYLE = r"(?:[ -](?:inspired|styled?|themed?|looks?|vibes?|feel))*(?: (?:livery|car|scheme|design|paint(?: ?job)?|body))?"
_C2 = rf"(?:(?P<c1>{A._C})(?:(?:,? and |, ){A._C})? )?"


def plan(brief):
    """(brief with the theme written out, what was put in or None)."""
    from . import feature as F, geometry as Q, wear as W
    for want, body, shape, rest in BOOK:
        m = re.search(rf"(?:\b(?:an?|the) )?{_C2}(?:{want.pattern}){_STYLE}(?P<after> in (?:{A._C})(?: and (?:{A._C}))?(?! (?:body|stripes?|flames?|mirrors?|wings?|accents?)))?", brief, re.I)
        if not m: continue
        cs = [c.lower() for c in re.findall(A._C, m[0][:want.search(m[0]).start()] + (m["after"] or ""), re.I)]; left = brief[:m.start()] + " " + brief[m.end():]
        named = re.search(rf"{A._C} (?:body|bodywork|base)\b", left, re.I); own = Q.plan(F.plan(left)[0])[1]          # their body colour, their shapes
        put = [] if named else [f"{cs[0] if cs else body} body" + (f" {rest}" if rest.startswith("fading") and not cs else "")]
        if shape and not own: put.append("with " + (re.sub(rf"\b{A._C}", cs[1], shape, count=1, flags=re.I) if len(cs) > 1 and re.search(A._C, shape, re.I) else f"{cs[1]} {shape}" if len(cs) > 1 else shape))
        if rest and not rest.startswith("fading") and not W.WANT.search(left): put.append(rest)
        text = ", ".join(put).replace(" body, with", " body with"); out = f"{brief[:m.start()]}{text}{brief[m.end():]}"
        return re.sub(r"\s+([,.])", r"\1", re.sub(r"\s{2,}", " ", out)).strip(" ,"), text
    return brief, None
