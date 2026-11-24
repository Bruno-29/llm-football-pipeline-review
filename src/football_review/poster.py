"""Render the A0 poster (own design) from results/poster/: HTML -> PDF via headless Chrome.

    python -m football_review.profile && python -m football_review.poster
Text blocks live in results/poster/texts_v2.json; figures are regenerated from saved labels.
"""

from __future__ import annotations

import json
import subprocess

from football_review.data import REPO_ROOT

OUT = REPO_ROOT / "results" / "poster"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def svg(name: str, cls: str = "fig") -> str:
    s = (OUT / name).read_text()
    s = s[s.index("<svg"):]
    return s.replace("<svg ", f'<svg class="{cls}" preserveAspectRatio="xMidYMid meet" ', 1)


CSS = """
@page { size: 841mm 1189mm; margin: 0; }
:root { --navy:#13294b; --blue:#2a78d6; --ink:#1b1b1a; --muted:#5d5d58; --line:#d6dbe3; --paper:#f6f4ef; --tint:#e9eff8; --green:#1baf7a; --orange:#eb6834; --pitch:#2f7d4f; }
* { box-sizing:border-box; }
html, body { margin:0; background:var(--paper); color:var(--ink); font-family:"Helvetica Neue", Arial, sans-serif; }
.page { width:841mm; height:1189mm; padding:13mm 15mm 10mm; display:flex; flex-direction:column; gap:6mm; overflow:hidden; }
header { background:var(--navy); color:#fff; border-radius:6mm; padding:10mm 14mm; display:grid; grid-template-columns: 95mm 1fr 120mm; align-items:center; gap:10mm; }
header .logo-l svg { width:95mm; height:auto; display:block; }
header .logo-r img { width:120mm; height:auto; display:block; }
header .ttl { text-align:center; }
header .t { font-size:54pt; font-weight:800; line-height:1.08; letter-spacing:-.01em; margin:0; }
header .sub { font-size:21pt; margin:4mm 0 0; color:#c9d7ee; line-height:1.3; }
header .who { font-size:20pt; margin:4mm 0 0; color:#e7edf7; }
header .who b { color:#fff; }
.row { display:grid; gap:7mm; }
.card { background:#fff; border-radius:5mm; padding:6mm 9mm; box-shadow:0 .6mm 0 var(--line); }
.card h2 { font-size:29pt; margin:0 0 3.5mm; color:var(--navy); font-weight:800; line-height:1.15; }
.card h2 small { font-size:17pt; color:var(--muted); font-weight:700; letter-spacing:.07em; display:block; margin-bottom:1.5mm; text-transform:uppercase; }
p, li { font-size:17pt; line-height:1.32; margin:0 0 2.2mm; }
ul { margin:0; padding-left:8mm; }
.q { font-size:24pt; font-weight:700; color:var(--navy); line-height:1.3; margin:0 0 3mm; }
.metrics { display:grid; grid-template-columns: repeat(3, 1fr); gap:5mm; }
.metric { border-left:2mm solid var(--pitch); padding:1mm 0 1mm 5mm; }
.metric b { font-size:25pt; display:block; }
.metric i { font-style:normal; font-size:15pt; color:var(--pitch); font-weight:800; letter-spacing:.05em; text-transform:uppercase; display:block; margin:1mm 0; }
.metric p { font-size:16.5pt; margin:1.5mm 0 0; }
.flow { display:grid; grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr auto 1fr; align-items:stretch; gap:3mm; }
.step { background:var(--tint); border-radius:4mm; padding:4mm 5mm; font-size:16pt; line-height:1.3; }
.step b { display:block; font-size:18pt; color:var(--navy); margin-bottom:1.5mm; }
.arrow { font-size:30pt; color:var(--muted); align-self:center; }
.fig { width:100%; height:auto; display:block; }
.fig.hero { max-height:250mm; }
.fig.ins { max-height:105mm; }
.metric strong { font-weight:800; }
.legend { font-size:15.5pt; color:var(--muted); margin:2mm 0 0; line-height:1.3; }
.grid3 { display:grid; grid-template-columns: repeat(3, 1fr); gap:7mm; }
.finding .big { font-size:44pt; font-weight:800; color:var(--blue); line-height:1; margin:1mm 0 3mm; }
.finding .big span { font-size:19pt; color:var(--muted); font-weight:600; }
.fa { font-size:20pt; line-height:1.45; color:var(--ink); margin:1mm 0 3mm; }
.fa b { color:var(--orange); font-size:23pt; }
.fa span { color:var(--muted); font-size:14pt; }
blockquote { margin:3mm 0 0; padding:2.5mm 0 2.5mm 5mm; border-left:1.6mm solid var(--orange); font-size:16pt; line-height:1.32; color:#33332f; font-style:italic; }
blockquote.good { border-left-color:var(--green); }
blockquote cite { display:block; font-style:normal; font-size:13.5pt; color:var(--muted); margin-top:1.5mm; }
.split { display:grid; grid-template-columns: 1.25fr 1fr; gap:7mm; align-items:stretch; }
.foot { display:grid; grid-template-columns: 1.15fr 1fr 17%; gap:7mm; }
.small p, .small li { font-size:14.5pt; }
.qr { width:78%; height:auto; display:block; margin:0 auto 2mm; }
"""


def render(T: dict) -> str:
    import base64
    qr = (OUT / "qr.svg").read_text() if (OUT / "qr.svg").exists() else ""
    ufmg = (OUT / "assets" / "ufmg-logo.svg").read_text()
    ufmg = ufmg[ufmg.index("<svg"):]
    ppgcc = base64.b64encode((OUT / "assets" / "ppgcc-50-horizontal.png").read_bytes()).decode()
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>LLM Reviewers Poster</title>
<style>{CSS}</style></head><body><div class="page">
<header>
 <div class="logo-l">{ufmg}</div>
 <div class="ttl"><p class="t">Can AI reviewers catch bugs in football analytics?</p>
 <p class="sub">{T['subtitle']}</p>
 <p class="who"><b>Bruno Martins de Sá Freire</b> · DCC — UFMG · AI Measurement Science · Final Project 2026</p></div>
 <div class="logo-r"><img src="data:image/png;base64,{ppgcc}" alt="PPGCC UFMG 50 anos"></div>
</header>
<div class="row" style="grid-template-columns: 0.95fr 1.1fr;">
 <section class="card"><h2><small>The question</small>{T['q_title']}</h2>{T['question']}</section>
 <section class="card"><h2><small>Football models in 30 seconds</small>Three ways to value what players do</h2>
  <div class="metrics">{T['metrics']}</div></section>
</div>
<section class="card"><h2><small>How we tested</small>Plant a verified bug, fix it, ask the AI to review both versions</h2>
 <div class="flow">{T['flow']}</div></section>
<section class="card"><h2><small>Main result · weak → strong</small>{T['hero_title']}</h2>
 {svg('fig_profile_fable.svg', 'fig hero')}<p class="legend">{T['hero_legend']}</p></section>
<div class="grid3">{T['findings']}</div>
<div class="split">
 <section class="card"><h2><small>Beyond code · reasoning or memory?</small>{T['insight_title']}</h2>{T['insight']}{svg('fig_insight.svg', 'fig ins')}</section>
 <section class="card"><h2><small>Takeaways</small>What this means for analysts</h2>{T['takeaways']}</section>
</div>
<div class="foot">
 <section class="card small"><h2><small>Rigour</small>How much to trust this</h2>{T['rigour']}</section>
 <section class="card small"><h2><small>Limits & next</small>What we cannot claim yet</h2>{T['limits']}</section>
 <section class="card small" style="text-align:center"><h2><small>Code & data</small>Reproduce it</h2>{qr}<p>{T['code']}</p></section>
</div>
</div></body></html>"""


def main():
    T = json.loads((OUT / "texts_v2.json").read_text())
    (OUT / "poster.html").write_text(render(T))
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT / 'poster.pdf'}", (OUT / "poster.html").as_uri()],
                   check=True, capture_output=True, timeout=180)
    print(OUT / "poster.pdf")


if __name__ == "__main__":
    main()
