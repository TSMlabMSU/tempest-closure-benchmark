"""The accuracy-against-cost image of the testing set, drawn from its data table alone.

Reads testing_map_data.csv (this folder); writes testing_map.png and testing_map.pdf beside it.  Only the rows with
shown = yes are drawn.  Up the page: the error of each method over the testing cases (geometric mean of the case
errors, each held at or above the floor 0.005); across: its run time relative to Fourier's law on the same machine,
measured on four training cases.  The label positions are found by the same search for free space every time; a few
are placed by hand (FIXED below).  The flight path on all 32 cases (its Coulomb half run by a prototype) is a
hollow circle.

usage (from the repository's top folder; needs matplotlib): python figure/make_figure.py
"""
import csv, math, textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FLOOR, N = 0.005, 32
FS = dict(label=8, pref_strict=True, pref={})
GROUP = {"baseline": dict(c="#ff9f0e", m="s", name="Baselines"),
         "existing": dict(c="#d62728", m="^", name="Existing closures (TEMPEST-model-bake-off repository)"),
         "proposed": dict(c="#000000", m="o", name="Proposed"),
         "reference": dict(c="0.6", m="D", name="Not a closure: the kinetic equation on a coarse velocity grid, for comparison")}
LEGEND_LONG = "Existing closures (TEMPEST-model-bake-off repository;\nrun unchanged, not retrained or retuned)"
TEXT = {"existing": "#d62728", "proposed": "black", "baseline": "#a65400", "reference": "0.45"}
NOTE = ("32 testing cases, not used for training. All closures run in one common setup. Run time is measured on four training cases and varies with the "
        "case. Preliminary; corrections welcome.")
# the dense group of existing chain closures: numbered markers and a key, in this order
COLUMN = ("Chain-closed q equation", "Chain + full second-order source", "Chain + q^2/p, in-loop tuned (beta, g, d)",
          "5-moment chain (q, r-r_M evolved)", "Dynamic chain J=4", "5-moment chain, T-gradient source", "Dynamic chain J=6, linear tail")
KEY = (1.45, 0.098)                                                  # top left of the key (data coordinates)
PAIRS = {"5-moment chain (q, r-r_M evolved)": [(-1, 0)], "Dynamic chain J=4": [(1, 0)],
         "5-moment chain, T-gradient source": [(-1, 0)], "Dynamic chain J=6, linear tail": [(1, 0)]}   # nearly coincident pairs
PREF = {"5-moment chain (q, r-r_M evolved)": [(-1, 0)], "Dynamic chain J=4": [(1, 0)]}
FLIGHT_X = 6.4
WRAP = {"learned kernel v2 + MLP ensemble (stateless, uses t)": 19, "learned kernel v2 + drive-rate term (stateless, uses t)": 19}
# hand-placed labels: name -> (x, y, ha, va) in data coordinates
FIXED = {"flight path (constant collision rate cases only: 16 of 32)": (5.7, 0.00485, "left", "top"),
         "Chain + q^2/p, in-loop tuned (beta, g, d)": (12.9, 0.0207, "left", "center"),
         "learned kernel v2 + drive-rate term (stateless, uses t)": (61.0, 0.0412, "center", "bottom"),
         "Chain q eq., depth kernel, source vt, corrected source": (65.5, 0.0272, "center", "bottom")}


def wrap(name):
    return textwrap.fill(name, 36 if name.startswith("flight path") else 30)


def place_labels(ax, pts, labels, extra=(), avoid=(), bold=(), merge=True, colors=None, fixed=None):
    """Each label at the nearest of a fan of positions around its dot that overlaps no dot, no label placed
    before it and stays inside the axes (else the least overlap); a thin line joins a label set further off."""
    fixed = fixed or {}                    # label index -> (x, y, ha, va) in data coordinates, placed by hand
    fig = ax.figure; fig.canvas.draw()
    tr, r = ax.transData, fig.canvas.get_renderer()
    box = ax.get_window_extent(r)
    xy = [tr.transform(p) for p in pts]
    labels = list(labels); owner = list(range(len(pts)))      # dots closer than 9 px share one label
    for i in range(len(pts)):
        for j in range(i):
            if merge and owner[j] == j and math.hypot(xy[i][0] - xy[j][0], xy[i][1] - xy[j][1]) < 9:
                labels[j] += " / " + labels[i]; labels[i] = ""; owner[i] = j; break
    texts = [ax.text(0, 0, l, fontsize=FS["label"], fontweight="bold" if i in bold else "normal", color=(colors[i] if colors else "black")) for i, l in enumerate(labels)]
    size = [(t.get_window_extent(r).width, t.get_window_extent(r).height) for t in texts]
    dots = [(x - 14, y - 14, x + 14, y + 14) for x, y in xy]          # other dots: keep a label clear of them
    line = [(x - 2, y - 2, x + 2, y + 2) for x, y in (tr.transform(p) for p in avoid)]
    placed = [tuple(t.get_window_extent(r).extents) for t in extra]
    for i, (fx, fy, ha, va) in fixed.items():
        texts[i].set_position((fx, fy)); texts[i].set_ha(ha); texts[i].set_va(va)
        placed.append(tuple(texts[i].get_window_extent(r).extents))

    def overlap(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0]))*max(0, min(a[3], b[3]) - max(a[1], b[1]))

    dirs = [(1, 0), (1, 1), (1, -1), (0, 1), (0, -1), (-1, 0), (-1, 1), (-1, -1)]
    order = sorted(range(len(pts)), key=lambda i: (-sum(1 for p in xy if math.hypot(p[0] - xy[i][0], p[1] - xy[i][1]) < 60), i))
    for i in order:
        if not labels[i] or i in fixed:
            continue
        (x, y), (w, h) = xy[i], size[i]
        best = None
        pref = FS["pref"].get(labels[i], [])
        passes = ([pref] if pref and FS.get("pref_strict") else []) + [pref + dirs]   # strict: a clear preferred side wins at any distance
        for cand in passes:
          for dist in (7, 14, 24, 36, 50, 66, 84):
            for ux, uy in cand:
                cx, cy = x + ux*(dist + w/2), y + uy*(dist + h/2)
                b = (cx - w/2, cy - h/2, cx + w/2, cy + h/2)
                g = (b[0] - 4, b[1] - 3, b[2] + 4, b[3] + 3)          # keep a small gap to lines and other labels
                s = sum(overlap(b, o) for k, o in enumerate(dots) if owner[k] != i and k != i) + sum(overlap(g, o) for o in line + placed)
                s += sum(overlap(b, (px - 7, py - 7, px + 7, py + 7)) for k, (px, py) in enumerate(xy) if k == i or owner[k] == i)   # its own dots
                s += 1e6*(b[0] < box.x0 + 2 or b[2] > box.x1 - 2 or b[1] < box.y0 + 2 or b[3] > box.y1 - 2)
                if best is None or s < best[0] - 1e-9:
                    best = (s, b, dist)
            if best[0] == 0:
                break
          if best[0] == 0:
            break
        s, b, dist = best
        placed.append(b)
        inv = tr.inverted()
        texts[i].set_position(inv.transform((b[0], b[1]))); texts[i].set_ha("left"); texts[i].set_va("bottom")
        if dist > 7:
            cx, cy = (b[0] + b[2])/2, (b[1] + b[3])/2
            ex = min(max(x, b[0]), b[2]); ey = min(max(y, b[1]), b[3])
            ux, uy = ex - x, ey - y; n = math.hypot(ux, uy) or 1.0
            (p0, p1) = inv.transform([(x + 5*ux/n, y + 5*uy/n), (ex, ey)])
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "-", color=(colors[i] if colors and colors[i] != "black" else "0.45"), lw=0.6, zorder=2)


def draw(pts, path):
    FS["pref"] = {wrap(k): v for k, v in PREF.items()}
    fig, ax = plt.subplots(figsize=(8.4, 7.0))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.tick_params(labelsize=9.5)
    for g, s in GROUP.items():
        for part in (False, True):        # a method run on part of the cases is drawn alike, without its own legend entry
            sel = [d for d in pts if d["whose"] == g and d["partial"] == part and not d["hollow"]]
            if sel:
                ax.scatter([d["cost"] for d in sel], [d["err"] for d in sel], marker=s["m"], s=46, zorder=3,
                           facecolors=s["c"], edgecolors=s["c"], linewidths=1.3, label=None if part else s["name"])
    hol = [d for d in pts if d["hollow"]]    # the flight path on all 32 cases (Coulomb half: prototype): a hollow circle, no legend entry
    if hol:
        ax.scatter([d["cost"] for d in hol], [d["err"] for d in hol], marker="o", s=46, zorder=3, facecolors="none", edgecolors="#000000", linewidths=1.3)
    lo = min(d["err"] for d in pts); hi = max(d["err"] for d in pts)
    ax.set_ylim(min(lo, FLOOR)/1.6, hi*1.8)
    xs = [d["cost"] for d in pts]; ax.set_xlim(min(xs)/2, max(xs)*4.2)
    x0, x1 = ax.get_xlim()
    ax.axhline(FLOOR, color="0.6", ls="-", lw=0.6, zorder=1)
    fl = ax.text(x0*1.08, FLOOR/1.06, "errors below 0.005 are counted as 0.005", ha="left", va="top", fontsize=8.5, color="0.35")
    ax.set_xlabel("Run time relative to Fourier's law (same machine)", fontsize=10.5)
    ax.set_ylabel(f"Normalized temperature error against the kinetic reference run\n(geometric mean over {N} testing cases)", fontsize=10.5)
    note = textwrap.fill(NOTE, 125)
    ax.text(0.5, -0.115, note, transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="0.25")
    leg = ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.155 - 0.03*note.count("\n")), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    t = [t for t in leg.get_texts() if t.get_text() == GROUP["existing"]["name"]]   # set after the layout: the plot keeps its size
    assert len(t) == 1
    t[0].set_text(LEGEND_LONG)
    geo = lambda a, b, k, n: math.exp(math.log(a) + k/n*(math.log(b) - math.log(a)))
    P = [(d["cost"], d["err"]) for d in pts]
    names = [wrap(d["name"]) for d in pts]
    colors = [TEXT[d["whose"]] for d in pts]
    extra, avoid = [fl], [(geo(x0, x1, k, 300), FLOOR) for k in range(301)]
    group = sorted((i for i, d in enumerate(pts) if d["name"] in COLUMN), key=lambda i: COLUMN.index(pts[i]["name"]))
    for k, i in enumerate(group, 1):            # numbers 1, 2, ... top to bottom, as the markers stand
        names[i] = str(k)
        FS["pref"][str(k)] = PAIRS.get(pts[i]["name"], [])
    fixed = {}
    for i, d in enumerate(pts):
        if d["name"] in FIXED and i not in group:
            fixed[i] = FIXED[d["name"]]
        if d["name"] in WRAP:
            names[i] = textwrap.fill(d["name"], WRAP[d["name"]])
    for i, f in fixed.items():
        if pts[i]["name"].startswith("flight path"):
            fixed[i] = (FLIGHT_X,) + tuple(f[1:])
    extra.append(ax.text(KEY[0], KEY[1], "\n".join(f"{k}  {pts[i]['name']}" for k, i in enumerate(group, 1)), ha="left", va="top",
                         fontsize=FS["label"], color=TEXT["existing"], linespacing=1.45))
    place_labels(ax, P, names, extra=tuple(extra), avoid=avoid, merge=False, colors=colors, fixed=fixed)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    with open(HERE / "testing_map_data.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    pts = [dict(name=r["name"], whose=r["whose"], err=float(r["err"]), cost=float(r["cost"]), partial=int(r["n"]) < N,
               hollow=r["name"].startswith("flight path, all 32"))
           for r in rows if r["shown"] == "yes"]
    draw(pts, "testing_map")
    for d in pts:
        print(f"{d['whose']:9s} {d['err']:.4f} {d['cost']:8.3f}  {d['name']}")


if __name__ == "__main__":
    main()
