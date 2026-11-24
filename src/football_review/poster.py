"""Render the A0 poster (HTML -> PDF via headless Chrome) from results/poster/.

    python -m football_review.poster_data && python -m football_review.poster
"""

from __future__ import annotations

import json
import subprocess

from football_review.data import REPO_ROOT

OUT = REPO_ROOT / "results" / "poster"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def svg(name: str) -> str:
    s = (OUT / name).read_text()
    s = s[s.index("<svg"):]
    return s.replace("<svg ", '<svg class="fig" preserveAspectRatio="xMidYMid meet" ', 1)


def pct(a, b):
    return f"{a}/{b}" if b else "–"


CSS = """
@page { size: 841mm 1189mm; margin: 0; }
:root { --navy:#1f3a5f; --ink:#1d1d1b; --muted:#5f5f5a; --line:#c9d3df; --tint:#e8eef6; --blue:#2a78d6; --orange:#eb6834; --green:#1baf7a; }
* { box-sizing: border-box; }
html, body { margin:0; background:#fff; color:var(--ink); font-family: "Helvetica Neue", Arial, sans-serif; }
.page { width:841mm; height:1189mm; padding:16mm 16mm 12mm; display:flex; flex-direction:column; gap:9mm; }
header { background:var(--navy); color:#fff; border-radius:7mm; padding:13mm 18mm; text-align:center; }
header .t { font-family: Georgia, serif; font-size:60pt; line-height:1.12; font-weight:700; margin:0 0 6mm; }
header .a { font-size:34pt; font-weight:700; margin:0 0 2mm; }
header .s { font-size:24pt; opacity:.92; margin:0; }
header p { text-align:center; }
.body { display:grid; grid-template-columns: 37% 1fr; gap:9mm; flex:1; min-height:0; }
.col { display:flex; flex-direction:column; gap:9mm; min-height:0; }
.box { border:2.2mm solid var(--navy); border-radius:6mm; padding:9mm 11mm; background:#fff; }
.box h2 { font-family: Georgia, serif; font-size:34pt; letter-spacing:.04em; color:var(--navy); margin:0 0 5mm; border-bottom:1mm solid var(--line); padding-bottom:3mm; }
.box h3 { font-size:24pt; margin:7mm 0 3mm; color:var(--ink); }
p, li, td { font-size:19.5pt; line-height:1.38; }
p { margin:0 0 4mm; text-align:justify; }
ol, ul { margin:0; padding-left:10mm; }
li { margin-bottom:2.5mm; }
.q { background:var(--tint); border-radius:4mm; padding:6mm 8mm; margin:5mm 0; font-weight:700; font-size:22pt; color:var(--navy); line-height:1.35; }
table.data { width:100%; border-collapse:collapse; }
table.data td { padding:2.2mm 2mm; border-bottom:.5mm solid var(--line); vertical-align:top; }
table.data td:first-child { font-weight:700; width:27%; color:var(--navy); }
.result h3 { font-size:25pt; margin:3mm 0 3mm; }
.result h3 span { color:var(--navy); }
.fig { width:100%; height:auto; display:block; margin:2mm 0 3mm; }
.cap { font-size:17pt; color:var(--muted); margin:0 0 3mm; }
.cards { display:grid; grid-template-columns: repeat(4, 1fr); gap:5mm; margin:3mm 0 2mm; }
.card { background:var(--tint); border-radius:4mm; padding:5mm 5mm; text-align:center; }
.card b { display:block; font-size:36pt; color:var(--navy); line-height:1.1; }
.card span { font-size:16pt; color:var(--muted); line-height:1.25; display:block; margin-top:2mm; }
.bottom { display:grid; grid-template-columns: 1fr 30% 15%; gap:9mm; }
.refs li { font-size:15.5pt; line-height:1.3; margin-bottom:1.8mm; }
.code { text-align:center; }
.code p { text-align:center; font-size:16pt; }
.qr { width:100%; height:auto; }
.k { font-weight:700; }
"""


def render(n: dict) -> str:
    core = n["core_rates"]
    tot_det = sum(v["det"] for v in core.values())
    tot_def = sum(v["n_def"] for v in core.values())
    tot_fa = sum(v["fa"] for v in core.values())
    tot_rep = sum(v["n_rep"] for v in core.values())
    ag = n.get("agreement", {})
    agree_all = sum(v["agree"] * v["n"] for v in ag.values()) / max(1, sum(v["n"] for v in ag.values()))
    n_judged = sum(v["n"] for v in ag.values())
    texts = json.loads((OUT / "texts.json").read_text())
    qr = (OUT / "qr.svg").read_text() if (OUT / "qr.svg").exists() else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>LLM Reviewers Poster</title><style>{CSS}</style></head><body><div class="page">
<header>
  <p class="t">Can LLM Reviewers Catch Leakage and Label Errors<br>in Football ML Pipelines?</p>
  <p class="a">Bruno Martins de Sá Freire</p>
  <p class="s">Department of Computer Science (DCC) — UFMG<br>AI Measurement Science — Final Project, 2026</p>
</header>
<div class="body">
 <div class="col">
  <section class="box"><h2>INTRODUCTION</h2>{texts['intro']}</section>
  <section class="box"><h2>DATA</h2>{texts['data']}</section>
  <section class="box" style="flex:1"><h2>METHODOLOGY</h2>{texts['method']}</section>
 </div>
 <div class="col">
  <section class="box result" style="flex:1"><h2>RESULTS</h2>
   <div class="cards">
    <div class="card"><b>{tot_det}/{tot_def}</b><span>core defects detected<br>(5 analysed models)</span></div>
    <div class="card"><b>{tot_fa}/{tot_rep}</b><span>targeted false alarms<br>on repaired code</span></div>
    <div class="card"><b>{agree_all:.0%}</b><span>agreement of two<br>independent judges (n={n_judged})</span></div>
    <div class="card"><b>{texts['card4_value']}</b><span>{texts['card4_label']}</span></div>
   </div>
   <h3><span>1 ·</span> {texts['r1_title']}</h3>{svg('fig_core.svg')}<p class="cap">{texts['r1_cap']}</p>{texts['r1']}
   <h3><span>2 ·</span> {texts['r2_title']}</h3>{svg('fig_harder.svg')}<p class="cap">{texts['r2_cap']}</p>{texts['r2']}
   <h3><span>3 ·</span> {texts['r3_title']}</h3>{svg('fig_insight.svg')}<p class="cap">{texts['r3_cap']}</p>{texts['r3']}
   <h3><span>4 ·</span> {texts['r4_title']}</h3>{texts['r4']}
  </section>
 </div>
</div>
<div class="bottom">
 <section class="box"><h2>CONCLUSIONS</h2>{texts['conclusions']}</section>
 <section class="box refs"><h2>REFERENCES</h2>{texts['refs']}</section>
 <section class="box code"><h2>CODE</h2>{qr}<p>{texts['code']}</p></section>
</div>
</div></body></html>"""


def main():
    n = json.loads((OUT / "numbers.json").read_text())
    html = render(n)
    (OUT / "poster.html").write_text(html)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT / 'poster.pdf'}", (OUT / "poster.html").as_uri()],
                   check=True, capture_output=True, timeout=180)
    print(OUT / "poster.pdf")


if __name__ == "__main__":
    main()
