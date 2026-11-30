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
        "KppppppMMpppppK.",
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
    if name == "mascot":  # add blinking eyes as their own group
        body += f'<g class="blink">{_rects(SPRITES["mascot_eyes"], px)}</g>'
    return (f'<svg class="px {cls}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">{body}</svg>')


def favicon():
    """The mascot as a small PIL image for the browser tab icon."""
    from PIL import Image

    rows = SPRITES["mascot"]
    eyes = SPRITES["mascot_eyes"]
    img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    for grid in (rows, eyes):
        for y, row in enumerate(grid):
            for x, ch in enumerate(row):
                if ch != "." and ch in PALETTE:
                    img.putpixel((x, y), tuple(int(PALETTE[ch][i:i + 2], 16) for i in (1, 3, 5)) + (255,))
    return img.resize((64, 64), Image.NEAREST)
