#!/usr/bin/env python3
"""build_page.py - render n1lab/explainer.md to the phone-width page the N1 lab serves (2026-12-04).

Handles exactly what the explainer uses: # and ## headings, paragraphs, *italics*, one <details> fold with a formula
line, and the projection diagram inserted after the paragraph that introduces the weight edit. The diagram's geometry
is computed (the orange arrow is the true projection of the blue one, the green arrow is at right angles to the
direction), not eyeballed. usage: build_page.py  (run from the repo root; writes n1lab/qwen4_short_explainer.html)
"""
import html
import math
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
ox, oy = 40, 120
d = (280, -130)
n = math.hypot(*d)
u = (d[0] / n, d[1] / n)
v = (210, -10)
k = v[0] * u[0] + v[1] * u[1]
pr = (k * u[0], k * u[1])
r = (v[0] - pr[0], v[1] - pr[1])
assert abs(r[0] * u[0] + r[1] * u[1]) < 1e-9
markers = "".join(f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
                  f'orient="auto"><path d="M0,0 L10,5 L0,10 z" class="{c}"/></marker>'
                  for i, c in [("mb", "hb"), ("mo", "ha"), ("mg", "hg")])
SVG = f'''<figure><svg viewBox="0 0 320 210" role="img" aria-label="Removing a direction: the blue arrow minus its orange part along the dashed line leaves the green arrow">
<defs>{markers}</defs>
<line x1="{ox - 30 * u[0]:.1f}" y1="{oy - 30 * u[1]:.1f}" x2="{ox + 300 * u[0]:.1f}" y2="{oy + 300 * u[1]:.1f}" class="dir"/>
<text x="196" y="22" class="lab">the "Hmm" direction</text>
<line x1="{ox}" y1="{oy}" x2="{ox + v[0]:.1f}" y2="{oy + v[1]:.1f}" class="before" marker-end="url(#mb)"/>
<text x="150" y="128" class="lab">what a layer would write</text>
<line x1="{ox}" y1="{oy}" x2="{ox + pr[0]:.1f}" y2="{oy + pr[1]:.1f}" class="after" marker-end="url(#mo)"/>
<text x="118" y="62" class="lab">the part along it</text>
<line x1="{ox}" y1="{oy}" x2="{ox + r[0]:.1f}" y2="{oy + r[1]:.1f}" class="left" marker-end="url(#mg)"/>
<line x1="{ox + pr[0]:.1f}" y1="{oy + pr[1]:.1f}" x2="{ox + v[0]:.1f}" y2="{oy + v[1]:.1f}" class="dir"/>
<text x="76" y="196" class="lab">what it writes after the edit</text>
</svg><figcaption>Every layer writes an arrow into the model's 2,048 numbers (blue). The edit works out how much of that arrow points along one direction (orange) and subtracts it, leaving the green arrow: everything else the layer wanted to say, minus that one lean.</figcaption></figure>'''


def inline(t):
    t = html.escape(t, quote=False)
    return re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)


out = []
for b in (HERE / "explainer.md").read_text(encoding="utf-8").split("\n\n"):
    b = b.strip()
    if not b:
        continue
    if b.startswith("# "):
        out.append(f"<h1>{inline(b[2:])}</h1>")
    elif b.startswith("## "):
        out.append(f"<h2>{inline(b[3:])}</h2>")
    elif b.startswith("<details"):
        out.append("<details><summary>The formula, when you want it</summary>")
    elif b.startswith("</details>"):
        out.append("</details>")
    elif b.startswith("W′ ="):
        out.append(f'<p class="formula">{inline(b)}</p>')
    else:
        out.append(f"<p>{inline(b)}</p>")
        if b.startswith("The clever bit comes next"):
            out.append(SVG)
STAMP = (HERE / "stamp.txt").read_text(encoding="utf-8").strip()
page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen4 short thinking</title><style>
:root{{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a66;--accent:#c2410c;--line:#2563eb;--rule:#e6e3dc;--ok:#15803d}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecebe6;--muted:#a3a29c;--accent:#fb923c;--line:#60a5fa;--rule:#33322f;--ok:#4ade80}}}}
body{{background:var(--bg);color:var(--fg);font:18px/1.6 Georgia,"Iowan Old Style",serif;margin:0;padding:24px 16px 64px}}
main{{max-width:640px;margin:0 auto}} h1{{font-size:1.6em;line-height:1.25;margin:.2em 0 .8em}} h2{{font-size:1.15em;margin:2em 0 .4em;font-family:system-ui,sans-serif}}
p{{margin:0 0 1em}} .stamp{{color:var(--muted);font:14px system-ui,sans-serif;margin-bottom:1.6em}}
details{{border:1px solid var(--rule);border-radius:8px;padding:.6em .9em;margin:0 0 1.2em}} summary{{cursor:pointer;font:15px system-ui,sans-serif;color:var(--muted)}}
.formula{{font:20px "Cambria Math",Georgia,serif;text-align:center;margin:1em 0}}
figure{{margin:1em 0 1.6em}} svg{{width:100%;height:auto}} figcaption{{color:var(--muted);font:14px/1.5 system-ui,sans-serif}}
.dir{{stroke:var(--muted);stroke-width:1.5;stroke-dasharray:5 5}} .before{{stroke:var(--line);stroke-width:3}} .after{{stroke:var(--accent);stroke-width:3}} .left{{stroke:var(--ok);stroke-width:3}}
.hb{{fill:var(--line)}} .ha{{fill:var(--accent)}} .hg{{fill:var(--ok)}} .lab{{fill:var(--muted);font:11px system-ui,sans-serif}}
</style></head><body><main>
<div class="stamp">{html.escape(STAMP)}</div>
{chr(10).join(out)}
</main></body></html>'''
(HERE / "qwen4_short_explainer.html").write_text(page, encoding="utf-8")
print("wrote", HERE / "qwen4_short_explainer.html", len(page), "bytes")
