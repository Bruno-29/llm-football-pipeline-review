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
table.mt { width:100%; border-collapse:collapse; margin:2mm 0 4mm; }
table.mt th { font-size:14.5pt; color:var(--navy); text-align:center; border-bottom:.8mm solid var(--navy); padding:2mm 1.5mm; line-height:1.2; }
table.mt td { font-size:17pt; text-align:center; border-bottom:.4mm solid var(--line); padding:2mm 1.5mm; }
table.mt td:first-child, table.mt th:first-child { text-align:left; font-weight:700; }
"""


LABEL = {"claude-opus-5-5": "Claude Opus 5.5", "claude-haiku-5-5": "Claude Haiku 5.5",
         "groq-gpt-oss-120b": "gpt-oss-120b", "groq-qwen3.8-27b": "Qwen3.8 27B",
         "groq-gpt-oss-20b": "gpt-oss-20b"}


def metrics_table(n: dict) -> str:
    m = json.loads((OUT / "metrics.json").read_text())
    core, allc = m["sdt_core"], m["sdt_all_code"]
    cons = {(r["model_id"], r["version"]): r for r in n.get("consistency", [])}
    rec = m.get("graded_recall", {})
    rows = []
    for k, name in LABEL.items():
        if k not in core:
            continue
        c, a = core[k], allc.get(k, {})
        agree = [cons.get((k, v), {}).get("exact_agreement") for v in ("defective", "repaired")]
        agree = [x for x in agree if x is not None]
        e5 = rec.get("E5_all", {}).get(k)
        rows.append(f"<tr><td>{name}</td><td>{c['hits']}/{c['n_def']}</td><td>{c['fas']}/{c['n_rep']}</td>"
                    f"<td>{c['d_prime']:.2f}</td><td>{a.get('d_prime', float('nan')):.2f}</td>"
                    f"<td>{c.get('pair_disc', float('nan')):.0%}</td>"
                    f"<td>{a.get('precision', float('nan')):.0%}</td><td>{a.get('hallucination', float('nan')):.0%}</td>"
                    f"<td>{(sum(agree) / len(agree)) if agree else float('nan'):.0%}</td>"
                    f"<td>{'–' if e5 is None else f'{e5:.0%}'}</td></tr>")
    return ('<table class="mt"><tr><th>Reviewer</th><th>Core hits</th><th>Core false alarms</th>'
            '<th>d′ core</th><th>d′ all code sets</th><th>Pair discr.</th><th>Precision</th>'
            '<th>Hallucination</th><th>3-run agreement</th><th>Insight recall (E5)</th></tr>'
            + "".join(rows) + "</table>")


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
   <h3><span>2 ·</span> {texts['r2_title']}</h3>{svg('fig_wright.svg')}<p class="cap">{texts['r2_cap']}</p>{texts['r2']}
   <h3><span>3 ·</span> {texts['r3_title']}</h3>{svg('fig_insight.svg')}<p class="cap">{texts['r3_cap']}</p>{texts['r3']}
   <h3><span>4 ·</span> {texts['r4_title']}</h3>{metrics_table(n)}{texts['r4']}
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
