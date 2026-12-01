"""
Hand-made pixel people for the header: six professions, each with its own little animation.

Every character is a 12 x 15 pixel grid. The body is static; the parts that move
(an arm, a prop, or the whole body) are drawn in their own <g> group so CSS in
app.py can rotate or bounce them. Same drawing style as the mascot in pixels.py.
"""

PX = 3  # size of one pixel in the SVG

COLORS = {
    "K": "#3D2C5C",  # outline
    "E": "#3D2C5C",  # eyes
    "R": "#FF9EC6",  # blush
    "S": "#F6C9A8",  # skin (light)
    "D": "#C68B5E",  # skin (medium)
    "T": "#8A5A3B",  # skin (deep)
    "A": "#3D2C5C",  # hair (dark)
    "B": "#7A4A2A",  # brown (hair, shovel handle, bag)
    "Y": "#E9C46A",  # blonde
    "N": "#22305E",  # navy (suit, pilot)
    "r": "#E5537A",  # red (tie)
    "w": "#FFFFFF",  # white (coat, shirt)
    "o": "#FFC857",  # gold (watch, pilot badge)
    "y": "#FFD23F",  # hard-hat yellow
    "O": "#FF8A3D",  # safety orange
    "G": "#9AA3B5",  # steel grey (shovel, stethoscope)
    "u": "#8FD3FF",  # goggles / chest piece
    "v": "#6BE36B",  # green liquid
    "c": "#6FD3C6",  # teal scrubs
    "l": "#B99CFF",  # lavender hoodie
    "j": "#4A6FB5",  # jeans
    "p": "#FFB3D1",  # pink
    "k": "#2E2A3A",  # charcoal (judge robe, turtleneck)
    "h": "#C0563A",  # auburn hair
    "q": "#7CC68A",  # sage cardigan
    "g": "#C9CDD6",  # grey hair
    "z": "#D9B77E",  # khaki
    "e": "#7C8A4A",  # olive
}

# Base body: A = hair, s = skin, C = clothes, L = legs. Arms are added per character.
TEMPLATE = [
    "...KKKK.....",
    "..KAAAAK....",
    ".KAAAAAAK...",
    ".KssssssK...",
    ".KsEssEsK...",
    ".KsRssRsK...",
    "..KssssK....",
    "..KCCCCK....",
    "..KCCCCK....",
    "..KCCCCK....",
    "..KCCCCK....",
    "..KLLLLK....",
    "..KLKKLK....",
    "..KLKKLK....",
    ".KKK..KKK...",
]


def arm_down(side, sleeve, skin):
    """A relaxed arm hanging at the side. side: 'L' or 'R'."""
    x, ox = (1, 0) if side == "L" else (8, 9)
    return [(x, 8, sleeve), (ox, 8, "K"), (x, 9, sleeve), (ox, 9, "K"), (x, 10, skin), (ox, 10, "K")]


def make_body(hair, skin, clothes, legs, top=None, overlay=()):
    rows = [r.replace("A", hair).replace("s", skin).replace("C", clothes).replace("L", legs) for r in TEMPLATE]
    if top:  # replace the first rows (hats, caps)
        for i, r in enumerate(top):
            rows[i] = r.replace("s", skin).replace("A", hair)
    grid = [list(r) for r in rows]
    for x, y, c in overlay:
        grid[y][x] = c
    return ["".join(r) for r in grid]


def rects(cells):
    return "".join(f'<rect x="{x * PX}" y="{y * PX}" width="{PX}" height="{PX}" fill="{COLORS[c]}"/>'
                   for x, y, c in cells if c in COLORS)


def grid_cells(rows):
    return [(x, y, c) for y, row in enumerate(rows) for x, c in enumerate(row) if c != "."]


def group(cls, origin, cells):
    ox, oy = origin
    return (f'<g class="{cls}" style="transform-origin:{ox * PX}px {oy * PX}px">'
            f'{rects(cells)}</g>')


def svg(inner, cls, title):
    w, h = 12 * PX, 15 * PX
    return (f'<svg class="px person {cls}" width="{w + 6}" height="{h + 7}" viewBox="0 0 {w} {h}" '
            f'shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="{title}"><g class="whole" style="transform-origin:{5 * PX}px {15 * PX}px">'
            f'{inner}</g></svg>')


# ---------------------------------------------------------------- the six people

def businessman():
    tie = [(3, 7, "w"), (6, 7, "w"), (4, 7, "r"), (5, 7, "r"), (4, 8, "r"), (5, 8, "r"), (4, 9, "r")]
    body = make_body("A", "D", "N", "N", overlay=tie)
    watch_arm = [(8, 8, "N"), (9, 8, "K"), (8, 9, "o"), (9, 9, "K"), (8, 10, "D"), (9, 10, "K")]
    left = [(1, 8, "N"), (0, 8, "K"), (1, 9, "N"), (0, 9, "K"), (1, 10, "D"), (0, 10, "K")]
    case = [(0, 11, "B"), (1, 11, "B"), (0, 12, "B"), (1, 12, "B"), (0, 13, "K"), (1, 13, "K")]
    inner = (rects(grid_cells(body) + left) + group("case", (1, 11), case)
             + group("arm watch", (8.5, 7.5), watch_arm))
    return svg(inner, "biz", "Businessman checking his watch")


def builder():
    hat = ["..KKKKKK....", ".KyyyyyyK...", "KyyyyyyyyK.."]
    vest = [(3, 9, "y"), (4, 9, "y"), (5, 9, "y"), (6, 9, "y")]
    body = make_body("B", "S", "O", "j", top=hat, overlay=vest)
    arm = [(8, 8, "O"), (9, 8, "S"), (8, 9, "K")]  # reaching to the shovel
    shovel = [(10, y, "B") for y in range(3, 12)] + [(9, 3, "B"), (11, 3, "B"),
              (9, 12, "G"), (10, 12, "G"), (11, 12, "G"), (9, 13, "G"), (10, 13, "G"), (11, 13, "G"),
              (10, 14, "G")]
    inner = group("lean", (5, 15), grid_cells(body) + arm_down("L", "O", "S") + arm) + rects(shovel)
    return svg(inner, "build", "Construction worker leaning on a shovel")


def doctor():
    coat = [(4, 8, "c"), (5, 8, "c"), (4, 9, "c"), (5, 9, "c"), (3, 7, "G"), (6, 7, "G")]
    body = make_body("B", "T", "w", "c", overlay=coat)
    wave = [(8, 7, "w"), (9, 7, "K"), (8, 6, "w"), (9, 6, "K"), (8, 5, "T"), (9, 5, "K"),
            (9, 4, "G"), (10, 4, "G"), (10, 5, "G"), (10, 6, "G"), (10, 7, "u"), (11, 7, "G")]
    inner = rects(grid_cells(body) + arm_down("L", "w", "T")) + group("arm wave", (8.5, 8), wave)
    return svg(inner, "doc", "Doctor waving a stethoscope")


def chemist():
    goggles = [(2, 4, "u"), (3, 4, "E"), (4, 4, "u"), (5, 4, "u"), (6, 4, "E"), (7, 4, "u"),
               (1, 4, "K"), (8, 4, "K"), (4, 9, "l")]
    body = make_body("Y", "S", "w", "N", overlay=goggles)
    arm = [(8, 8, "w"), (9, 8, "w"), (10, 8, "S"), (8, 9, "K"), (9, 9, "K")]
    vial = [(10, 9, "K"), (9, 10, "K"), (10, 10, "w"), (11, 10, "K"), (9, 11, "K"), (10, 11, "v"),
            (11, 11, "K"), (9, 12, "K"), (10, 12, "v"), (11, 12, "K"), (10, 13, "K")]
    inner = rects(grid_cells(body) + arm_down("L", "w", "S") + arm) + group("vial", (10.5, 8.5), vial)
    return svg(inner, "chem", "Chemist with goggles swinging a green vial")


def pilot():
    cap = ["..KKKKKK....", ".KwwwwwwK...", "KKNNoNNKKK.."]
    shirt = [(3, 7, "o"), (6, 7, "o"), (4, 7, "N"), (5, 7, "N"), (4, 8, "N"), (4, 9, "N"), (6, 9, "o")]
    body = make_body("A", "D", "w", "N", top=cap, overlay=shirt)
    salute = [(8, 8, "w"), (9, 8, "K"), (8, 9, "w"), (9, 9, "K"), (8, 10, "D"), (9, 10, "K")]
    inner = rects(grid_cells(body) + arm_down("L", "w", "D")) + group("arm salute", (8.5, 7.5), salute)
    return svg(inner, "pilot", "Pilot in a captain's hat saluting")


def engineer():
    strap = [(6, 7, "B"), (5, 8, "B"), (4, 9, "B"), (3, 10, "B")]
    body = make_body("A", "S", "l", "j", overlay=strap)
    bag = [(0, 10, "K"), (1, 10, "K"), (2, 10, "K"), (0, 11, "B"), (1, 11, "B"), (2, 11, "K"),
           (0, 12, "B"), (1, 12, "B"), (2, 12, "K"), (0, 13, "K"), (1, 13, "K")]
    left = [(1, 8, "l"), (0, 8, "K"), (1, 9, "S"), (0, 9, "K")]
    inner = rects(grid_cells(body) + left + arm_down("R", "l", "S") + bag)
    return svg(inner, "eng", "Software engineer hopping with a laptop bag")


def chef():
    hat = [".KwwwwwK....", ".KwwwwwwK...", "..KKKKKK...."]
    coat = [(4, 7, "r"), (5, 7, "r"), (4, 8, "K"), (5, 9, "K"), (4, 10, "K")]
    body = make_body("A", "S", "w", "k", top=hat, overlay=coat)
    pan = [(8, 8, "w"), (9, 8, "K"), (8, 9, "w"), (9, 9, "K"), (8, 10, "S"), (9, 10, "k"),
           (10, 10, "G"), (11, 10, "G"), (10, 11, "K"), (11, 11, "K")]
    pancake = [(10, 9, "o"), (11, 9, "o")]
    inner = (rects(grid_cells(body) + arm_down("L", "w", "S")) + group("arm pan", (8.5, 7.5), pan)
             + group("pancake", (10.5, 9.5), pancake))
    return svg(inner, "chef", "Chef flipping a pancake")


def painter():
    beret = ["....KKK.....", "..KrrrrK....", ".KrrrrrrKK.."]
    smock = [(3, 8, "p"), (6, 9, "y"), (4, 10, "v"), (5, 8, "l")]
    body = make_body("B", "T", "u", "N", top=beret, overlay=smock)
    brush = [(8, 8, "u"), (9, 8, "K"), (9, 7, "T"), (10, 6, "B"), (11, 5, "B")]
    tip = '<rect class="tip" x="{}" y="{}" width="{}" height="{}"/>'.format(11 * PX, 4 * PX, PX, PX)
    palette_board = [(0, 9, "B"), (1, 9, "B"), (0, 10, "B"), (1, 10, "p"), (2, 10, "K"), (0, 11, "y"),
                     (1, 11, "B"), (0, 12, "K"), (1, 12, "K")]
    inner = (rects(grid_cells(body) + palette_board)
             + f'<g class="arm dab" style="transform-origin:{8.5 * PX}px {8 * PX}px">{rects(brush)}{tip}</g>')
    return svg(inner, "paint", "Painter dabbing with a paintbrush")


def farmer():
    hat = ["...KKKK.....", "..KyyyyK....", "KyyyyyyyyK.."]
    overalls = [(3, 7, "r"), (6, 7, "r"), (3, 8, "o"), (6, 8, "o")]
    body = make_body("B", "D", "j", "j", top=hat, overlay=overalls)
    fork = ([(9, 0, "G"), (11, 0, "G"), (9, 1, "G"), (11, 1, "G"), (9, 2, "G"), (10, 2, "G"), (11, 2, "G")]
            + [(10, y, "B") for y in range(3, 14)] + [(8, 8, "j"), (9, 8, "D"), (9, 9, "K")])
    inner = rects(grid_cells(body) + arm_down("L", "j", "D")) + group("fork", (10, 14), fork)
    return svg(inner, "farm", "Farmer holding a pitchfork")


def zookeeper():
    hat = ["...KKKK.....", "..KzzzzK....", "KKeeeeeeKK.."]
    pockets = [(3, 8, "e"), (6, 8, "e"), (3, 7, "z"), (6, 7, "z")]
    body = make_body("B", "S", "z", "e", top=hat, overlay=pockets)
    fish_arm = [(8, 8, "z"), (9, 8, "K"), (8, 9, "z"), (9, 9, "K"), (8, 10, "S"), (9, 10, "K"),
                (9, 11, "u"), (10, 11, "u"), (11, 11, "G"), (11, 10, "G"), (10, 12, "K")]
    inner = rects(grid_cells(body) + arm_down("L", "z", "S")) + group("arm feed", (8.5, 7.5), fish_arm)
    return svg(inner, "zoo", "Zookeeper holding out a fish")


def penguin():
    body = [
        (3, 8, "K"), (4, 8, "K"), (5, 8, "K"), (6, 8, "K"),
        (2, 9, "K"), (3, 9, "K"), (4, 9, "w"), (5, 9, "w"), (6, 9, "K"), (7, 9, "K"),
        (2, 10, "K"), (3, 10, "w"), (4, 10, "E"), (5, 10, "w"), (6, 10, "E"), (7, 10, "K"),
        (2, 11, "K"), (3, 11, "w"), (4, 11, "O"), (5, 11, "O"), (6, 11, "w"), (7, 11, "K"),
        (2, 12, "K"), (3, 12, "w"), (4, 12, "w"), (5, 12, "w"), (6, 12, "w"), (7, 12, "K"),
        (3, 13, "K"), (4, 13, "w"), (5, 13, "w"), (6, 13, "K"),
        (3, 14, "O"), (4, 14, "O"), (5, 14, "O"), (6, 14, "O"),
    ]
    left_wing = [(1, 11, "K"), (1, 12, "K")]
    right_wing = [(8, 11, "K"), (8, 12, "K")]
    inner = (rects(body) + group("wing wl", (1.5, 11), left_wing) + group("wing wr", (8.5, 11), right_wing))
    return svg(inner, "peng", "Penguin waddling")


def officer():
    cap = ["..KKKKKK....", ".KNNoNNNK...", "KKKKKKKKK..."]
    uniform = [(5, 8, "o"), (3, 7, "N"), (6, 7, "N"), (3, 10, "K"), (4, 10, "K"), (5, 10, "K"), (6, 10, "K")]
    body = make_body("B", "S", "u", "N", top=cap, overlay=uniform)
    leash_arm = [(8, 8, "u"), (9, 8, "K"), (8, 9, "u"), (9, 9, "K"), (8, 10, "S"), (9, 10, "K"),
                 (9, 11, "r"), (10, 11, "r"), (11, 12, "r")]
    inner = rects(grid_cells(body) + arm_down("L", "u", "S") + leash_arm)
    return svg(inner, "cop", "Police officer holding a leash")


def police_dog():
    """German-shepherd-style K9 facing left toward the officer, in a navy vest."""
    body = [
        (2, 6, "K"), (4, 6, "K"),
        (1, 7, "K"), (2, 7, "B"), (3, 7, "K"), (4, 7, "B"), (5, 7, "K"),
        (6, 9, "K"), (7, 9, "K"), (8, 9, "K"), (9, 9, "K"), (10, 9, "K"),
        (6, 10, "N"), (7, 10, "o"), (8, 10, "N"), (9, 10, "B"), (10, 10, "K"),
        (5, 11, "N"), (6, 11, "N"), (7, 11, "N"), (8, 11, "N"), (9, 11, "D"), (10, 11, "K"),
        (3, 12, "K"), (4, 12, "D"), (5, 12, "D"), (6, 12, "D"), (7, 12, "D"), (8, 12, "D"), (9, 12, "D"),
        (10, 12, "K"),
        (3, 13, "K"), (4, 13, "D"), (5, 13, "K"), (8, 13, "K"), (9, 13, "D"), (10, 13, "K"),
        (3, 14, "K"), (4, 14, "K"), (5, 14, "K"), (8, 14, "K"), (9, 14, "K"), (10, 14, "K"),
        (0, 11, "r"),  # leash clip at the collar
    ]
    head = [
        (0, 8, "K"), (1, 8, "B"), (2, 8, "B"), (3, 8, "B"), (4, 8, "B"), (5, 8, "K"),
        (0, 9, "K"), (1, 9, "D"), (2, 9, "E"), (3, 9, "D"), (4, 9, "B"), (5, 9, "D"),
        (0, 10, "K"), (1, 10, "D"), (2, 10, "D"), (3, 10, "D"), (4, 10, "D"), (5, 10, "D"),
        (1, 11, "p"), (2, 11, "K"), (3, 11, "D"), (4, 11, "D"),
    ]
    tail = [(11, 10, "B"), (11, 9, "B"), (11, 8, "K")]
    bark = [(x, 0, "K") for x in range(5)] + [(x, 5, "K") for x in range(5)] + [
        (0, y, "K") for y in range(1, 5)] + [(4, y, "K") for y in range(1, 5)] + [
        (1, 1, "w"), (2, 1, "r"), (3, 1, "w"), (1, 2, "w"), (2, 2, "r"), (3, 2, "w"),
        (1, 3, "w"), (2, 3, "w"), (3, 3, "w"), (1, 4, "w"), (2, 4, "r"), (3, 4, "w")]
    inner = (rects(body) + group("head", (4, 10), head) + group("tail", (10.5, 10.5), tail)
             + group("bark", (2, 5), bark))
    return svg(inner, "k9", "Police dog wagging its tail")


def judge():
    collar = [(4, 7, "w"), (5, 7, "w"), (4, 8, "w"), (3, 11, "k"), (4, 11, "k"), (5, 11, "k"), (6, 11, "k")]
    body = make_body("g", "S", "k", "k", overlay=collar)
    gavel = [(8, 8, "k"), (9, 8, "K"), (8, 9, "k"), (9, 9, "K"), (8, 10, "S"),
             (9, 10, "B"), (10, 10, "B"), (11, 9, "B"), (11, 10, "B"), (11, 11, "B")]
    inner = rects(grid_cells(body) + arm_down("L", "k", "S")) + group("arm gavel", (8.5, 7.5), gavel)
    return svg(inner, "judge", "Judge tapping a gavel")


def teacher():
    body = make_body("h", "D", "q", "N", overlay=[(4, 8, "w"), (4, 9, "w")])
    book = [(1, 8, "q"), (0, 8, "K"), (1, 9, "r"), (0, 9, "r"), (1, 10, "r"), (0, 10, "r"), (2, 9, "K"),
            (2, 10, "K"), (0, 11, "K"), (1, 11, "K")]
    pointer = [(8, 8, "q"), (9, 8, "K"), (9, 7, "D"), (10, 6, "B"), (11, 5, "B"), (11, 4, "w")]
    inner = rects(grid_cells(body) + book) + group("arm point", (8.5, 8), pointer)
    return svg(inner, "teach", "Teacher pointing with a pointer stick")


def architect():
    glasses = [(2, 4, "K"), (3, 4, "u"), (4, 4, "K"), (5, 4, "K"), (6, 4, "u"), (7, 4, "K")]
    body = make_body("A", "T", "k", "j", overlay=glasses)
    blueprint = [(8, 8, "k"), (9, 8, "K"), (8, 9, "T"), (7, 10, "K"), (8, 10, "u"), (9, 10, "u"),
                 (10, 10, "u"), (11, 10, "K"), (8, 11, "K"), (9, 11, "w"), (10, 11, "K")]
    inner = rects(grid_cells(body) + arm_down("L", "k", "T")) + group("arm plan", (8.5, 7.5), blueprint)
    return svg(inner, "arch", "Architect holding a rolled-up blueprint")


PEOPLE = [businessman, builder, doctor, chemist, pilot, engineer, judge, teacher, architect,
          chef, painter, farmer, zookeeper, penguin, officer, police_dog]


def crowd_html() -> str:
    return '<div class="crowd">' + "".join(f() for f in PEOPLE) + "</div>"


CROWD_CSS = """
.hero {padding-bottom: 86px !important;}
.crowd {position: absolute; right: 18px; bottom: 10px; display: flex; gap: 3px; align-items: flex-end;}
.crowd svg.person {overflow: visible;}
.crowd svg.person g {transform-box: view-box;}
/* businessman: lifts his watch to look at it */
.biz .watch {animation: watch 4s ease-in-out infinite;}
@keyframes watch {0%,30%,85%,100% {transform: rotate(0);} 42%,72% {transform: rotate(125deg);}}
/* construction worker: leans on the shovel */
.build .lean {animation: lean 3s ease-in-out infinite;}
@keyframes lean {0%,100% {transform: rotate(0);} 50% {transform: rotate(7deg);}}
/* doctor: waves the stethoscope around */
.doc .wave {animation: wave2 1s ease-in-out infinite;}
@keyframes wave2 {0%,100% {transform: rotate(-22deg);} 50% {transform: rotate(18deg);}}
/* chemist: the vial dangles and swings */
.chem .vial {animation: dangle 1.6s ease-in-out infinite;}
@keyframes dangle {0%,100% {transform: rotate(-20deg);} 50% {transform: rotate(20deg);}}
/* pilot: sways, salutes now and then */
.pilot .whole {animation: sway 3.4s ease-in-out infinite;}
.pilot .salute {animation: salute 5s ease-in-out infinite;}
@keyframes sway {0%,100% {transform: rotate(-2deg);} 50% {transform: rotate(2deg);}}
@keyframes salute {0%,55%,90%,100% {transform: rotate(0);} 62%,82% {transform: rotate(165deg);}}
/* software engineer: hops */
.eng .whole {animation: hop 1.1s ease-in-out infinite;}
@keyframes hop {0%,100% {transform: translateY(0) scaleY(1);} 10% {transform: translateY(0) scaleY(.9);}
                45% {transform: translateY(-9px) scaleY(1.04);} 80% {transform: translateY(0) scaleY(1);}}
/* judge: taps the gavel */
.judge .gavel {animation: gavel 1.4s ease-in infinite;}
@keyframes gavel {0%,40%,100% {transform: rotate(0);} 20% {transform: rotate(-40deg);} 30% {transform: rotate(4deg);}}
/* teacher: points at the board */
.teach .point {animation: point 1.8s ease-in-out infinite;}
@keyframes point {0%,100% {transform: rotate(0);} 25% {transform: rotate(-14deg);} 50% {transform: rotate(0);}
                  75% {transform: rotate(-14deg);}}
/* architect: lifts the blueprint to look at it */
.arch .plan {animation: plan 3.2s ease-in-out infinite;}
@keyframes plan {0%,20%,90%,100% {transform: rotate(0);} 40%,70% {transform: rotate(70deg);}}
/* chef: flips a pancake */
.chef .pan {animation: pan 1.6s ease-in-out infinite;}
.chef .pancake {animation: flip 1.6s ease-in-out infinite;}
@keyframes pan {0%,100% {transform: rotate(0);} 15% {transform: rotate(-12deg);} 30% {transform: rotate(0);}}
@keyframes flip {0%,15% {transform: translateY(0) rotate(0);} 35% {transform: translateY(-10px) rotate(180deg);}
                 55%,100% {transform: translateY(0) rotate(360deg);}}
/* painter: dabs the brush, the paint changes colour */
.paint .dab {animation: dab 1.2s ease-in-out infinite;}
.paint .tip {animation: tip 3.6s steps(1) infinite; fill: #F0628E;}
@keyframes dab {0%,100% {transform: rotate(0);} 50% {transform: rotate(18deg);}}
@keyframes tip {0% {fill: #F0628E;} 33% {fill: #FFC857;} 66% {fill: #6BE36B;}}
/* farmer: thumps the pitchfork */
.farm .fork {animation: thump 1.5s ease-in-out infinite;}
@keyframes thump {0%,100% {transform: translateY(0);} 40% {transform: translateY(-5px);} 55% {transform: translateY(0);}}
/* zookeeper: holds the fish out to the penguin; the penguin waddles and flaps */
.zoo .feed {animation: feed 2.6s ease-in-out infinite;}
@keyframes feed {0%,25%,90%,100% {transform: rotate(0);} 40%,75% {transform: rotate(-55deg);}}
.peng .whole {animation: waddle .5s ease-in-out infinite alternate;}
.peng .wl {animation: flapl .25s ease-in-out infinite alternate;}
.peng .wr {animation: flapr .25s ease-in-out infinite alternate;}
@keyframes waddle {from {transform: rotate(-8deg);} to {transform: rotate(8deg);}}
@keyframes flapl {from {transform: rotate(0);} to {transform: rotate(35deg);}}
@keyframes flapr {from {transform: rotate(0);} to {transform: rotate(-35deg);}}
.crowd svg.peng {margin-left: -12px;}
/* police officer: stands steady; the dog wags and bobs its head */
.cop .whole {animation: sway 4s ease-in-out infinite;}
.k9 .tail {animation: wag .35s ease-in-out infinite;}
.k9 .head {animation: pant 1.2s ease-in-out infinite;}
@keyframes wag {0%,100% {transform: rotate(-28deg);} 50% {transform: rotate(20deg);}}
@keyframes pant {0%,100% {transform: translateY(0) rotate(0);} 50% {transform: translateY(1px) rotate(-6deg);}}
.crowd svg.k9 {margin-left: -10px;}
/* ---------- reactions to the result (the hero gets a mood-* class) ---------- */
.crowd .bark {display: none;}
.hero.mood-high .crowd .bark {display: inline; animation: barkpop .45s steps(2) infinite;}
@keyframes barkpop {0% {transform: translateY(0) scale(1);} 50% {transform: translateY(-2px) scale(1.1);}}
.hero.mood-high .crowd svg.person .whole {animation: panic .22s linear infinite !important;}
.hero.mood-high .crowd svg.person:nth-child(odd) .whole {animation-delay: .07s !important;}
@keyframes panic {0%,100% {transform: translate(-1px, 0);} 50% {transform: translate(1px, -1px);}}
.hero.mood-high .judge .gavel {animation-duration: .45s;}
.hero.mood-high .k9 .tail {animation-duration: .18s;}
.hero.mood-high .biz .case {animation: dropcase .7s ease-in forwards;}
.hero.mood-high .biz .watch {animation: none;}
@keyframes dropcase {to {transform: translate(-2px, 5px) rotate(-90deg);}}
.hero.mood-low .crowd svg.person .whole {animation: cheer .7s ease-in-out infinite !important;}
.hero.mood-low .crowd svg.person:nth-child(3n+1) .whole {animation-delay: .12s !important;}
.hero.mood-low .crowd svg.person:nth-child(3n+2) .whole {animation-delay: .24s !important;}
@keyframes cheer {0%,100% {transform: translateY(0);} 40% {transform: translateY(-8px);}}
.hero.mood-medium .crowd svg.person .whole {animation: wonder 1.8s ease-in-out infinite !important;}
@keyframes wonder {0%,100% {transform: rotate(-4deg);} 50% {transform: rotate(4deg);}}
.hero.mood-checking .crowd svg.person .whole {animation: lookin 1s ease-in-out infinite alternate !important;}
@keyframes lookin {from {transform: translateY(0);} to {transform: translateY(-2px) rotate(-3deg);}}
@media (max-width: 900px) {.crowd {right: 10px; gap: 0;} .crowd svg {width: 30px; height: 37px;}}
@media (max-width: 560px) {.crowd svg {width: 22px; height: 27px;} .hero {padding-bottom: 60px !important;}}
"""
