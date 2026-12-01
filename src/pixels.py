"""
Hand-made pixel art for the Streamlit app (no emoji anywhere).

Each sprite is a little grid of letters; each letter is a color, "." is empty.
pixel_svg() turns a grid into a crisp SVG made of squares, and the CSS in app.py
animates the parts (blinking eyes, waving flag, twinkling sparkles).
"""

PALETTE = {
    "K": "#3D2C5C",  # outline / ink
    "p": "#D8EEFF",  # lens glass
    "W": "#FFFFFF",  # shine
    "E": "#3D2C5C",  # eyes
    "R": "#FF9EC6",  # blush
    "M": "#3D2C5C",  # mouth
    "H": "#B99CFF",  # handle
    "r": "#F0628E",  # red
    "y": "#FFC857",  # yellow
    "g": "#5CCB95",  # green
    "w": "#FFFFFF",  # white
    "s": "#FFE38A",  # sparkle
    "b": "#FFB3D1",  # pink
    "l": "#C9B8FF",  # lavender
    "t": "#A8E6CF",  # mint
}

SPRITES = {
    # Magnifying-glass buddy (the mascot). Eyes are drawn separately so they can blink.
    "mascot": [
        ".....KKKKK......",
        "...KKpppppKK....",
        "..KppWWppppK....",
        ".KppWWppppppK...",
        ".KpWpppppppppK..",
        "KpppppppppppppK.",
        "KpppppppppppppK.",
        "KpRRpppppppRRpK.",
        "KpppppppppppppK.",
        ".KpppppppppppK..",
        ".KpppppppppppK..",
        "..KpppppppppKH..",
        "...KKpppppKKHHH.",
        ".....KKKKK..HHHH",
        ".............HHH",
        "..............H.",
    ],
    "mascot_eyes": [
        "................",
        "................",
        "................",
        "................",
        "................",
        "....EE....EE....",
        "....EE....EE....",
    ],
    "sparkle": [
        "..s..",
        "..s..",
        "sswss",
        "..s..",
        "..s..",
    ],
    "flag": [  # high risk: a waving red flag
        "KK.........",
        "KKKKKKKK...",
        "KKrrrrrrK..",
        "KKrrwrrrrK.",
        "KKrrrrrrrrK",
        "KKrrrrrrrK.",
        "KKrrrrrrK..",
        "KKKKKKKK...",
        "KK.........",
        "KK.........",
        "KK.........",
        "KKKK.......",
    ],
    "warn": [  # medium risk: a little caution sign
        ".....KK.....",
        "....KyyK....",
        "....KyyK....",
        "...KyKKyK...",
        "...KyKKyK...",
        "..KyyKKyyK..",
        "..KyyKKyyK..",
        ".KyyyyyyyyK.",
        ".KyyyKKyyyK.",
        "KyyyyyyyyyyK",
        "KKKKKKKKKKKK",
    ],
    "shield": [  # low risk: a shield with a check
        "KKKKKKKKKKKK",
        "KggggggggggK",
        "KgggggggggwK",
        "KggggggggwwK",
        "KgwggggggwgK",
        "KgwwggggwwgK",
        "KggwwggwwggK",
        ".KggwwwwgggK",
        ".KgggwwgggK.",
        "..KggggggK..",
        "...KggggK...",
        "....KKKK....",
    ],
    "paper": [  # "Check a posting" section
        "KKKKKKK...",
        "KwwwwwKK..",
        "KwKKKwwKK.",
        "KwwwwwwwK.",
        "KwKKKKKwK.",
        "KwwwwwwwK.",
        "KwKKKKwwK.",
        "KwwwwwwwK.",
        "KwbbbwwwK.",
        "KKKKKKKKK.",
    ],
    "house": [  # "Check the company" section
        "....KK....",
        "...KllK...",
        "..KllllK..",
        ".KllllllK.",
        "KKKKKKKKKK",
        ".KwwwwwwK.",
        ".KwKwwKwK.",
        ".KwwwwwwK.",
        ".KwwKKwwK.",
        ".KKKKKKKK.",
    ],
    "heart": [
        ".KK.KK.",
        "KbbKbbK",
        "KbwbbbK",
        "KbbbbbK",
        ".KbbbK.",
        "..KbK..",
        "...K...",
    ],
    "red_dot": [
        "KK...KK",
        "KrK.KrK",
        ".KrKrK.",
        "..KrK..",
        ".KrKrK.",
        "KrK.KrK",
        "KK...KK",
    ],
    "box_x": [
        "KKKKKKK",
        "KrwwwrK",
        "KwrwrwK",
        "KwwrwwK",
        "KwrwrwK",
        "KrwwwrK",
        "KKKKKKK",
    ],
    "box_ok": [
        "KKKKKKK",
        "KwwwwwK",
        "KwwwwgK",
        "KgwwgwK",
        "KwgwgwK",
        "KwwgwwK",
        "KKKKKKK",
    ],
    "green_dot": [
        "......K",
        ".....Kg",
        "K...KgK",
        "gK.KgK.",
        "KgKgK..",
        ".KgK...",
        "..K....",
    ],
}


def _rects(rows, px):
    out = []
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != "." and ch in PALETTE:
                out.append(f'<rect x="{x * px}" y="{y * px}" width="{px}" height="{px}" fill="{PALETTE[ch]}"/>')
    return "".join(out)


def pixel_svg(name: str, px: int = 4, cls: str = "") -> str:
    """Return an inline SVG for a sprite; px = size of one pixel."""
    rows = SPRITES[name]
    w, h = max(len(r) for r in rows) * px, len(rows) * px
    body = _rects(rows, px)
    if name == "mascot":  # face drawn separately so it can change with the mood
        return mascot_svg(px, "normal", cls)
    return (f'<svg class="px {cls}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">{body}</svg>')


MASCOT_EYES = {
    "normal": [(4, 5), (5, 5), (4, 6), (5, 6), (10, 5), (11, 5), (10, 6), (11, 6)],
    "happy": [(3, 6), (4, 5), (5, 5), (6, 6), (9, 6), (10, 5), (11, 5), (12, 6)],
    "worried": [(4, 5), (5, 5), (4, 6), (5, 6), (10, 5), (11, 5), (10, 6), (11, 6),
                (4, 4), (5, 3), (10, 3), (11, 4)],
    "squint": [(3, 6), (4, 6), (5, 6), (10, 6), (11, 6), (12, 6)],
}
MASCOT_MOUTH = {
    "normal": [(7, 8), (8, 8)],
    "happy": [(6, 8), (7, 9), (8, 9), (9, 8)],
    "worried": [(6, 9), (7, 8), (8, 8), (9, 9)],
    "squint": [(7, 8), (8, 8)],
}


def mascot_svg(px: int = 7, face: str = "normal", cls: str = "") -> str:
    """The magnifying-glass mascot with a face: normal (blinks), happy, worried (sweats) or squint."""
    rows = SPRITES["mascot"]
    w, h = 16 * px, 16 * px
    body = _rects(rows, px)
    cell = lambda x, y, c="E": f'<rect x="{x * px}" y="{y * px}" width="{px}" height="{px}" fill="{PALETTE[c]}"/>'
    eyes = "".join(cell(x, y) for x, y in MASCOT_EYES[face])
    body += f'<g class="blink">{eyes}</g>' if face == "normal" else eyes
    body += "".join(cell(x, y, "M") for x, y in MASCOT_MOUTH[face])
    if face == "worried":
        body += f'<g class="sweat">{cell(13, 2, "p")}{cell(13, 3, "p")}{cell(14, 3, "p")}</g>'
    return (f'<svg class="px mascot-svg face-{face} {cls}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">{body}</svg>')


def favicon():
    """The mascot as a small PIL image for the browser tab icon."""
    from PIL import Image

    rows = SPRITES["mascot"]
    rgb = lambda c: tuple(int(PALETTE[c][i:i + 2], 16) for i in (1, 3, 5)) + (255,)
    img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch != "." and ch in PALETTE:
                img.putpixel((x, y), rgb(ch))
    for x, y in MASCOT_EYES["normal"] + MASCOT_MOUTH["normal"]:
        img.putpixel((x, y), rgb("E"))
    return img.resize((64, 64), Image.NEAREST)


PAPER_BLANK = [
    "KKKKKKK...",
    "KwwwwwKK..",
    "KwwwwwwKK.",
    "KwwwwwwwK.",
    "KwwwwwwwK.",
    "KwwwwwwwK.",
    "KwwwwwwwK.",
    "KwwwwwwwK.",
    "KwwwwwwwK.",
    "KKKKKKKKK.",
]

PEN = [  # nib at bottom-left (0, 5)
    "....KK",
    "...KlK",
    "..KlK.",
    ".KlK..",
    "KyK...",
    "K.....",
]


def writing_svg(px: int = 3, size: int = 60) -> str:
    """Animated pixel paper with a pen writing three lines (CSS classes .ln1-3 and .pen in app.py)."""
    oy = 3  # paper is drawn 3 pixels down so the pen has room above it
    paper = "".join(
        f'<rect x="{x * px}" y="{(y + oy) * px}" width="{px}" height="{px}" fill="{PALETTE[c]}"/>'
        for y, row in enumerate(PAPER_BLANK) for x, c in enumerate(row) if c in PALETTE)
    lines = ""
    for i, (y, length, color) in enumerate([(5, 5, "K"), (7, 5, "K"), (9, 3, "b")], start=1):
        lines += (f'<rect class="ln ln{i}" x="{2 * px}" y="{y * px}" width="{length * px}" height="{px}" '
                  f'fill="{PALETTE[color]}"/>')
    pen = "".join(
        f'<rect x="{x * px}" y="{y * px}" width="{px}" height="{px}" fill="{PALETTE[c]}"/>'
        for y, row in enumerate(PEN) for x, c in enumerate(row) if c in PALETTE)
    w, h = 14 * px, 14 * px
    return (f'<svg class="px writing" width="{size}" height="{size}" viewBox="0 0 {w} {h}" shape-rendering="crispEdges" '
            f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">{paper}{lines}<g class="pen">{pen}</g></svg>')


EYE = [
    "...KKKKKK...",
    ".KKwwwwwwKK.",
    ".KwwwwwwwwK.",
    "KwwwwwwwwwwK",
    "KwwwwwwwwwwK",
    "KwwwwwwwwwwK",
    "KwwwwwwwwwwK",
    "KwwwwwwwwwwK",
    ".KwwwwwwwwK.",
    ".KKwwwwwwKK.",
    "...KKKKKK...",
]
PUPIL = [(4, 4, "K"), (5, 4, "K"), (6, 4, "K"), (7, 4, "K"),
         (4, 5, "K"), (5, 5, "w"), (6, 5, "K"), (7, 5, "K"),
         (4, 6, "K"), (5, 6, "K"), (6, 6, "K"), (7, 6, "K")]


def eyes_svg(px: int = 9) -> str:
    """Two big pixel eyes whose pupils dart left and right (animated by .pupil in app.py)."""
    cell = lambda x, y, c: f'<rect x="{x * px}" y="{y * px}" width="{px}" height="{px}" fill="{PALETTE[c]}"/>'
    out = ""
    for ox in (0, 14):  # second eye 14 pixels to the right
        out += "".join(cell(x + ox, y, c) for y, row in enumerate(EYE) for x, c in enumerate(row) if c != ".")
        out += f'<g class="pupil">{"".join(cell(x + ox, y, c) for x, y, c in PUPIL)}</g>'
    w, h = 26 * px, 11 * px
    return (f'<svg class="px eyes" width="{w}" height="{h}" viewBox="0 0 {w} {h}" shape-rendering="crispEdges" '
            f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">{out}</svg>')
