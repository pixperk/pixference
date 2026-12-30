#!/usr/bin/env python3
"""Draw ref/ablation.svg from the table in ref/ablation.md, so the chart and the
numbers cannot drift apart. No dependencies: the SVG is written by hand.

    cd ref && python3 -I ablation_svg.py
"""
import pathlib

here = pathlib.Path(__file__).parent
rows = []
for line in (here / "ablation.md").read_text().splitlines():
    # the file also carries a three-column instrument table, so take only rows
    # with the step table's eight cells
    if (not line.startswith("|") or line.startswith("| step")
            or set(line) <= set("| -") or line.count("|") != 9):
        continue
    cells = [c.strip() for c in line.strip("|").split("|")]
    step, sha, _t1, _t3, _t12, best, gain = cells[:7]
    rows.append({
        "step": step.replace("`", ""),
        "sha": sha.strip("`"),
        "best": float(best.strip("*")),
        "gain": gain.strip("*"),
    })

W, PAD, LABEL, ROW, BAR = 940, 24, 326, 44, 26
H = PAD * 2 + 58 + len(rows) * ROW + 20
top = max(r["best"] for r in rows)
plot = W - PAD - LABEL - 132
BG, INK, MUTE = "#fbfaf7", "#1b1b1a", "#8a8782"
BAR_C, WIN, FLAT, LOSS = "#2f6f6b", "#2f6f6b", "#8a8782", "#c2643a"


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def gain_colour(g):
    if g == "baseline":
        return MUTE
    v = float(g.rstrip("x"))
    if v < 1.0:
        return LOSS
    return WIN if v >= 1.10 else FLAT


out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">',
    f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    f'<text x="{PAD}" y="{PAD + 18}" font-size="17" font-weight="600" fill="{INK}">'
    f'pixference: what each change bought</text>',
    f'<text x="{PAD}" y="{PAD + 38}" font-size="11.5" fill="{MUTE}">'
    f'gpt-2 124M, greedy, 128 tokens, best thread count, median of 5 runs, each commit in its own worktree'
    f'</text>',
]

y = PAD + 58
for r in rows:
    w = max(2, round(plot * r["best"] / top))
    cy = y + BAR / 2
    out += [
        f'<text x="{PAD}" y="{cy + 4}" font-size="12.5" fill="{INK}">{esc(r["step"])}</text>',
        f'<text x="{PAD + LABEL - 12}" y="{cy + 4}" font-size="11" fill="{MUTE}" '
        f'text-anchor="end">{r["sha"]}</text>',
        f'<rect x="{PAD + LABEL}" y="{y}" width="{w}" height="{BAR}" rx="2" fill="{BAR_C}"/>',
        f'<text x="{PAD + LABEL + w + 9}" y="{cy + 4}" font-size="12.5" font-weight="600" '
        f'fill="{INK}">{r["best"]:.1f}</text>',
        f'<text x="{W - PAD}" y="{cy + 4}" font-size="12" text-anchor="end" '
        f'fill="{gain_colour(r["gain"])}">{r["gain"]}</text>',
    ]
    y += ROW

# computed, not written: a hardcoded multiplier went stale the first time the
# sweep grew a row
total = rows[-1]["best"] / rows[0]["best"]
out += [
    f'<text x="{PAD}" y="{H - PAD + 2}" font-size="11" fill="{MUTE}">'
    f'tok/s, and the gain over the step above it. '
    f'{total:.2f}x from the first row to the last.</text>',
    '</svg>',
]

(here / "ablation.svg").write_text("\n".join(out) + "\n")
print(f"wrote ablation.svg, {len(rows)} rows, top {top} tok/s")
