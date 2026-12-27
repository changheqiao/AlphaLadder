"""The nine organizations as charts: writes build/organizations.svg.

    python org-results/org_charts.py

The drawings follow the nine templates as first written (orchestrator/org/templates/). Eight workers in every
team; a manager, reviewer or committee seat is extra. Colours are CSS variables with the same values as
fallbacks, so a page that puts the SVG in line can set its own.
"""
from pathlib import Path

INK, MUTE, RULE, FIELD = "var(--ink, #1a1817)", "var(--mute, #65564f)", "var(--rule, #d8b5a9)", "var(--field, #fff6f2)"
CLARET, TEAL = "var(--claret, #990f3d)", "var(--teal, #0d7680)"
WIDTH, PANEL, HEIGHT = 920, 280, 690
EIGHT = [round(22 + i * 236 / 7, 1) for i in range(8)]     # eight workers in a row
FOUR = [38, 106, 174, 242]                                 # four pairs


def person(x, y):
    return f'<circle cx="{x}" cy="{y - 6.5}" r="4"/><path d="M{x - 7.5} {y + 8}v-2.5a7.5 7.5 0 0 1 15 0v2.5z"/>'


def people(points):
    return f'<g fill="{INK}">' + "".join(person(x, y) for x, y in points) + "</g>"


def box(cx, y, width, label, color, radius):
    return (f'<rect x="{cx - width / 2}" y="{y}" width="{width}" height="22" rx="{radius}" fill="{FIELD}" stroke="{color}" stroke-width="1.4"/>'
            f'<text x="{cx}" y="{y + 15.2}" font-size="12" font-weight="600" text-anchor="middle" fill="{color}">{label}</text>')


def seat(cx, y, width, label):
    """A manager, reviewer or committee seat."""
    return box(cx, y, width, label, CLARET, 11)


def record(cx, y, width, label):
    """What the team shares."""
    return box(cx, y, width, label, TEAL, 2)


def pair(cx, y, label=None):
    """Two workers in a box of their own."""
    out = f'<rect x="{cx - 28}" y="{y}" width="56" height="{46 if label else 27}" rx="5" fill="none" stroke="{INK}" stroke-width="1"/>'
    out += people([(cx - 10, y + (17 if label else 14)), (cx + 10, y + (17 if label else 14))])
    if label:
        out += f'<text x="{cx}" y="{y + 40}" font-size="11" text-anchor="middle" fill="{MUTE}">{label}</text>'
    return out


def path(d, color=INK, arrow=False, dashed=False):
    marker = f' marker-end="url(#oc-{"c" if color == CLARET else "i"})"' if arrow else ""
    dash = ' stroke-dasharray="4 3"' if dashed else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{dash}{marker}/>'


def note(x, y, text, anchor="middle"):
    return f'<text x="{x}" y="{y}" font-size="11" text-anchor="{anchor}" fill="{MUTE}">{text}</text>'


def fan(cx, top, bus, xs, bottom, color=CLARET, arrow=True):
    """From one point down to a row: a stem, a bar across, and a drop to each place."""
    out = path(f"M{cx} {top}V{bus}M{min(xs)} {bus}H{max(xs)}", color)
    return out + "".join(path(f"M{x} {bus}V{bottom}", color, arrow) for x in xs)


def shared(y, label="library · ledger · board"):
    """Eight workers at height y who all read one record below them."""
    return (people([(x, y) for x in EIGHT]) + fan(140, y + 32, y + 22, EIGHT, y + 11, TEAL, False)
            + record(140, y + 32, 190, label))


def flat():
    return shared(64)


def functional():
    out = seat(140, 30, 60, "Lead") + fan(140, 52, 62, FOUR, 72)
    for x, name in zip(FOUR, ("Idea", "Code", "Test", "Validation")):
        out += people([(x - 9, 86), (x + 9, 86)])
        out += f'<text x="{x}" y="110" font-size="11.5" text-anchor="middle" fill="{INK}">{name}</text>'
    out += "".join(path(f"M{x + 22} 86H{x + 45}", arrow=True) for x in FOUR[:3])
    return out + path("M242 116V127", arrow=True) + record(242, 128, 64, "library")


def groups(top, labels, line):
    return top + line + "".join(pair(x, 72, label) for x, label in zip(FOUR, labels))


def divisional():
    return (groups(record(140, 30, 210, "accepted factors, read by all"), "ABCD", fan(140, 52, 62, FOUR, 72, TEAL, False))
            + note(140, 136, "each division has its own ledger and board"))


def pods():
    return (groups(seat(140, 30, 60, "CIO"), "ABCD", fan(140, 52, 62, FOUR, 71)) + note(178, 45, "allocates budget", "start")
            + note(140, 136, "each pod has its own library, ledger and board"))


def gate(name, rule):
    """Eight workers, a body that decides, and the library behind it."""
    return (people([(x, 44) for x in EIGHT]) + path(f"M{EIGHT[0]} 64H{EIGHT[-1]}")
            + "".join(path(f"M{x} 54V64") for x in EIGHT) + path("M140 64V76", arrow=True) + seat(140, 77, 150, name)
            + path("M140 99V117", arrow=True) + note(148, 111, rule, "start") + record(140, 118, 190, "library, read by everyone"))


def matrix():
    out = ""
    for x in (138, 233):
        out += seat(x, 30, 86, "Division lead") + path(f"M{x} 52V70", CLARET, True) + path(f"M{x} 98V110", CLARET, True)
        out += pair(x, 71) + pair(x, 111)
    for y in (84.5, 124.5):
        out += seat(45, y - 11, 90, "Function lead") + path(f"M90 {y}H109", CLARET, True) + path(f"M166 {y}H204", CLARET, True)
    return out


def lab():
    return (seat(140, 30, 50, "PI") + "".join(path(f"M140 52L{x} 77", CLARET, True, True) for x in EIGHT) + shared(90))


def startup():
    return seat(140, 30, 74, "Founder") + fan(140, 52, 62, EIGHT, 77) + shared(90)


# name, whether it has been run, drawing, two lines under it
PANELS = (
    ("Flat", True, flat, ("No manager. Everyone reads everything", "and chooses their own work.")),
    ("Functional", True, functional, ("A factor passes through four stages of two", "seats. The validation stage accepts it.")),
    ("Divisional", False, divisional, ("Divisions work apart and share only the", "factors that the program has accepted.")),
    ("Pods", True, pods, ("Pods cannot read one another. The CIO sees", "their scores and moves budget between them.")),
    ("Investment committee", True, lambda: gate("Committee, 3 seats", "2 of 3 votes"),
     ("Everyone reads everything. A factor needs", "two of three votes to join the library.")),
    ("Matrix", True, matrix, ("A worker holds a direction from each of two", "leads; the function lead accepts factors.")),
    ("Academic lab", True, lab, ("A flat team with a PI who advises before", "each round. The advice binds nobody.")),
    ("Red team", False, lambda: gate("Red team, 2 seats", "unless rejected"),
     ("Builders read everything. A factor joins", "unless a red-team seat rejects it.")),
    ("Startup", False, startup, ("The founder sets one direction for all and", "can change it after a round without gain.")),
)


def legend():
    out, y = "", 21
    for x, mark, label in (
            (10, people([(18, y - 3)]), "worker, eight in every team"),
            (212, f'<rect x="212" y="{y - 12}" width="30" height="16" rx="8" fill="{FIELD}" stroke="{CLARET}" stroke-width="1.4"/>',
             "manager or reviewer seat"),
            (418, f'<rect x="418" y="{y - 12}" width="30" height="16" rx="2" fill="{FIELD}" stroke="{TEAL}" stroke-width="1.4"/>',
             "shared by the team"),
            (582, path(f"M582 {y - 4}H610", CLARET, True), "directs"),
            (682, path(f"M682 {y - 4}H710", CLARET, True, True), "advises"),
            (784, path(f"M784 {y - 4}H812", arrow=True), "work passes on")):
        out += mark + f'<text x="{x + 38}" y="{y}" font-size="12" fill="{MUTE}">{label}</text>'
    return out


def figure():
    arrows = "".join(
        f'<marker id="oc-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0 0L10 5L0 10z" fill="{color}"/></marker>' for name, color in (("i", INK), ("c", CLARET)))
    label = ("Nine small organization charts in a grid of three by three: flat, functional, divisional, pods, investment "
             "committee, matrix, academic lab, red team and startup. Each shows eight workers, any manager or reviewer seats, "
             "what the team shares, and who directs or accepts work.")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{label}" '
           f'font-family="Libre Franklin, Helvetica Neue, Arial, sans-serif">', f"<defs>{arrows}</defs>", legend()]
    for index, (name, ran, draw, lines) in enumerate(PANELS):
        x, y = 10 + (index % 3) * 310, 56 + (index // 3) * 215
        out.append(f'<g transform="translate({x} {y})">')
        out.append(f'<path d="M0 0H{PANEL}" stroke="{RULE}" stroke-width="1"/>')
        out.append(f'<text x="0" y="19" font-size="15" font-weight="800" fill="{INK}">{name}</text>')
        if not ran:
            out.append(note(PANEL, 19, "not run", "end"))
        out.append(draw())
        out += [f'<text x="0" y="{170 + 16 * line}" font-size="12" fill="{MUTE}">{text}</text>' for line, text in enumerate(lines)]
        out.append("</g>")
    return "\n".join(out) + "\n</svg>\n"


if __name__ == "__main__":
    target = Path(__file__).parent / "build" / "organizations.svg"
    target.parent.mkdir(exist_ok=True)
    target.write_text(figure())
    print(f"wrote {target}")
