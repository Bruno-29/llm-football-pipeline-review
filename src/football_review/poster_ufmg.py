"""60x90 cm poster (designed on an 841 x 1261.5 mm canvas, zoomed to 600 x 900 mm) in the UFMG/PPGCC course template style (navy header, white logo box, serif section
titles, navy-bordered boxes, two columns + bottom row). Same content and figures as poster.py.

    python -m football_review.poster_ufmg
"""

from __future__ import annotations

import base64
import json
import re
import subprocess

from football_review.data import REPO_ROOT
from football_review.poster import CHROME, OUT, svg

CSS = """
@page { size: 600mm 900mm; margin: 0; }
html, body { width:600mm; height:900mm; overflow:hidden; }
:root { --navy:#1f3a5f; --ink:#1d1d1b; --muted:#55554f; --line:#c9d3df; --tint:#e8eef6; --blue:#2a78d6; --orange:#eb6834; --green:#1baf7a; }
* { box-sizing:border-box; }
html, body { margin:0; background:#fff; color:var(--ink); font-family:"Helvetica Neue", Arial, sans-serif; }
.page { zoom:0.713436; width:841mm; height:1261.5mm; padding:13mm 14mm 10mm; display:flex; flex-direction:column; gap:7mm; overflow:hidden; }
header { background:var(--navy); border-radius:6mm; padding:9mm 12mm; display:grid; grid-template-columns: 118mm 1fr 118mm; align-items:center; gap:10mm; }
.logo-l svg { width:100%; height:auto; display:block; }
header .ttl { text-align:center; color:#fff; }
header p { text-align:center !important; }
header .t { font-family: Georgia, "Times New Roman", serif; font-size:50pt; font-weight:700; line-height:1.12; margin:0; }
header .st { font-size:30pt; font-style:italic; color:#dfe6f1; margin:3mm 0 0; }
header .a { font-size:28pt; font-weight:700; margin:5mm 0 1.5mm; }
header .s { font-size:22pt; margin:0; color:#dfe6f1; line-height:1.35; }
header img { width:118mm; height:auto; display:block; }
.body { display:grid; grid-template-columns: 37% 1fr; gap:7mm; flex:1; min-height:0; }
.col { display:flex; flex-direction:column; gap:7mm; min-height:0; }
.box { border:1.8mm solid var(--navy); border-radius:6mm; padding:7mm 9mm; background:#fff; }
.box h2 { font-family: Georgia, "Times New Roman", serif; font-size:36pt; letter-spacing:.04em; color:var(--navy); margin:0 0 4mm; padding-bottom:2.5mm; border-bottom:.8mm solid var(--line); }
.box h3 { font-size:27pt; margin:5mm 0 2mm; color:var(--ink); }
.box h3 span { color:var(--navy); }
p, li, td { font-size:25pt; line-height:1.36; }
p { margin:0 0 2.5mm; text-align:justify; }
ul, ol { margin:0; padding-left:8mm; }
li { margin-bottom:1.6mm; }
.q { background:var(--tint); border-radius:4mm; padding:5mm 7mm; margin:3mm 0; font-weight:700; font-size:27pt; color:var(--navy); line-height:1.32; text-align:left; }
.metrics { display:flex; flex-direction:column; gap:3mm; }
.metric { border-left:1.6mm solid var(--navy); padding:.5mm 0 .5mm 4mm; }
.metric i { font-style:normal; font-size:20pt; color:var(--navy); font-weight:800; letter-spacing:.05em; text-transform:uppercase; }
.metric b { display:block; font-size:25pt; margin:.5mm 0; }
.metric p { font-size:23pt; margin:0; }
.metric strong { font-weight:800; }
.steps { counter-reset:s; margin:0; padding:0; list-style:none; }
.steps li { margin:0 0 2.2mm; padding-left:10mm; position:relative; }
.steps li::before { counter-increment:s; content:counter(s) "."; position:absolute; left:0; font-weight:800; color:var(--navy); }
.fig { width:100%; height:auto; display:block; }
.fig.hero { max-height:330mm; }
.fig.ins { max-height:235mm; }
.cap { font-size:16pt; color:var(--muted); margin:1mm 0 2mm; text-align:left; }
.findings { display:grid; grid-template-columns: repeat(3, 1fr); gap:6mm; margin-top:2mm; }
.findings2 { display:grid; grid-template-columns: 1fr 1fr; gap:7mm; margin-top:3mm; }
.finding { background:#f6f8fb; border-radius:4mm; padding:4mm 5mm; }
.finding h4 { font-size:26pt; margin:0 0 2mm; color:var(--navy); }
.finding .big { font-size:30pt; font-weight:800; color:var(--blue); line-height:1; margin:1mm 0 2mm; }
.finding .big span { font-size:23pt; color:var(--muted); font-weight:600; }
.finding p { font-size:23pt; text-align:left; }
.fa { font-size:23pt; line-height:1.4; margin:0 0 2mm; }
.fa b { color:var(--orange); font-size:23pt; }
.fa span { color:var(--muted); font-size:12pt; }
blockquote { margin:2mm 0 0; padding:1.5mm 0 1.5mm 4mm; border-left:1.4mm solid var(--orange); font-size:22pt; line-height:1.3; font-style:italic; color:#33332f; }
blockquote.good { border-left-color:var(--green); }
blockquote cite { display:block; font-style:normal; font-size:13.5pt; color:var(--muted); margin-top:1mm; }
.bottom { display:grid; grid-template-columns: 1fr 30% 15%; gap:7mm; }
.refs li { font-size:21pt; line-height:1.28; margin-bottom:1.2mm; }
.code { text-align:center; }
.code p { text-align:center; font-size:21pt; }
.qr { width:80%; height:auto; display:block; margin:0 auto 2mm; }
.small p, .small li { font-size:23pt; }
"""


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s)


def render() -> str:
    T = json.loads((OUT / "texts_v2.json").read_text())
    old = json.loads((OUT / "texts.json").read_text())
    ufmg = (OUT / "assets" / "ufmg-classic-white.svg").read_text()
    ufmg = ufmg[ufmg.index("<svg"):]
    ppgcc = base64.b64encode((OUT / "assets" / "ppgcc-50-horizontal.png").read_bytes()).decode()
    qr = (OUT / "qr.svg").read_text() if (OUT / "qr.svg").exists() else ""
    steps = re.findall(r'<div class="step"><b>(.*?)</b>(.*?)</div>', T["flow"])
    def _clean(a):
        return re.sub(r"^\d+ · ", "", a)

    steps_html = "<ol class='steps'>" + "".join(
        f"<li><b>{_clean(a)}.</b> {b}</li>" for a, b in steps) + "</ol>"
    # Findings: turn the poster.py cards into compact numbered cards.
    cards = re.findall(r'<section class="card finding"><h2><small>(.*?)</small>(.*?)</h2>(.*?)</section>',
                       T["findings"], flags=re.S)
    hits_line = re.search(r'<div class="big">(\d+/\d+)', T["findings"]).group(1) + \
        " bugs found when the packet shows the symptom; buried in correct code with no output, weaker models miss more."
    finds = "".join(f'<div class="finding"><h4>{k + 1} · {title}</h4>{body}</div>'
                    for k, (_, title, body) in enumerate(cards))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>LLM Reviewers Poster</title>
<style>{CSS}</style></head><body><div class="page">
<header>
 <div class="logo-l">{ufmg}</div>
 <div class="ttl"><p class="t">Can LLM Reviewers Catch Leakage and Label Errors<br>in Football ML Pipelines?</p>
  <p class="st">Measuring LLMs as reviewers of xG, xT and VAEP implementations</p>
  <p class="a">Bruno Martins de Sá Freire</p>
  <p class="s">Department of Computer Science (DCC) — UFMG · AI Measurement Science — Final Project, 2026</p></div>
 <div><img src="data:image/png;base64,{ppgcc}" alt="PPGCC UFMG 50 anos"></div>
</header>
<div class="body">
 <div class="col">
  <section class="box"><h2>INTRODUCTION</h2>{T['question']}</section>
  <section class="box"><h2>DATA &amp; FOOTBALL MODELS</h2>
   <p>{_strip_tags(T['subtitle'])}</p><div class="metrics">{T['metrics']}</div></section>
  <section class="box" style="flex:1"><h2>METHODOLOGY</h2>{steps_html}
   <h3>Measurement lens</h3>{T['lens']}</section>
 </div>
 <div class="col">
  <section class="box" style="flex:1"><h2>RESULTS</h2>
   <h3><span>Main result ·</span> {T['hero_title']}</h3>
   {svg('fig_profile_fable.svg', 'fig hero')}<p>{T.get('sparse_line', '')}</p>
   <div class="findings2">
    <div class="finding"><h4>1 · Easy with tells, harder when hidden</h4>
     <p>{hits_line}</p>{svg('fig_tells.svg', 'fig')}</div>
    <div class="finding"><h4>2 · When nothing is wrong, they invent a bug</h4>
     <p>Share of hard-mode reviews with a wrong claim. Only Opus stays mostly quiet on correct code.</p>
     {svg('fig_invent.svg', 'fig')}</div>
   </div>
   <h3><span>3 ·</span> {T['insight_title']}</h3>{T['insight']}{svg('fig_insight.svg', 'fig ins')}
  </section>
 </div>
</div>
<div class="bottom">
 <section class="box small"><h2>CONCLUSIONS</h2>{T['takeaways']}<h3>Limits &amp; next</h3>{T['limits']}</section>
 <section class="box refs"><h2>REFERENCES</h2>{old['refs']}</section>
 <section class="box code"><h2>CODE</h2>{qr}<p>{T['code']}</p></section>
</div>
</div></body></html>"""


def main():
    (OUT / "poster.html").write_text(render())
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT / 'poster.pdf'}", (OUT / "poster.html").as_uri()],
                   check=True, capture_output=True, timeout=180)
    import pypdf
    print(OUT / "poster.pdf", "pages:", len(pypdf.PdfReader(str(OUT / "poster.pdf")).pages))


if __name__ == "__main__":
    main()
