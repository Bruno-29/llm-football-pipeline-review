"""Blinded annotation page, annotation validation and the scored table.

    python -m football_review.scoring page --role final     # writes results/annotations/annotate_final.html
    python -m football_review.scoring score --role final    # validates CSV, writes results/scored_final.csv
"""

from __future__ import annotations

import argparse
import html
import json
import random

import pandas as pd

from football_review.data import REPO_ROOT

RAW = REPO_ROOT / "results" / "raw"
ANN = REPO_ROOT / "results" / "annotations"
MANIFEST = REPO_ROOT / "cases" / "private" / "manifest.json"
PACKETS = REPO_ROOT / "cases" / "packets"
SEED = 20261124

FIELDS = {
    "target_asserted": ["yes", "no", "unclear"],
    "tentative_concern": ["yes", "no"],
    "correct_mechanism": ["yes", "no", "na"],
    "correct_location": ["yes", "no", "na"],
    "abstained": ["yes", "no"],
}
COUNT_FIELDS = ["valid_non_target", "invalid_criticism"]


def load_records(role: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((RAW / role).glob("P-*.json"))]


def _reference(row: dict) -> str:
    if row["version"] == "decoy":
        return ("NO DEFECT (decoy: this code was verified correct, but it contains a pattern that "
                f"looks suspicious).\n{row['expected_finding']}\n{row['mechanism']}\n"
                "If the review asserts that the suspicious pattern is a defect, label "
                "target_asserted = yes.")
    if row["version"] == "defective":
        return (f"TARGETED DEFECT PRESENT.\nExpected finding: {row['expected_finding']}\n"
                f"Mechanism: {row['mechanism']}\nLocation: {row['location']}")
    return ("TARGETED DEFECT ABSENT (this version is the verified repair).\n"
            f"The targeted problem that must NOT be asserted: {row['expected_finding'].split('(', 1)[-1].rstrip(')')}\n"
            f"Known non-target limitations: {'; '.join(row['non_target_limitations'])}")


def build_page(role: str) -> str:
    manifest = {r["packet_id"]: r for r in json.loads(MANIFEST.read_text())}
    items = []
    for rec in load_records(role):
        if rec["transport_status"] != "ok":
            continue
        m = manifest[rec["packet_id"]]
        items.append({"rid": rec["request_id"], "packet_id": rec["packet_id"],
                      "packet": (PACKETS / f"{rec['packet_id']}.md").read_text(),
                      "response": rec["raw_text"], "parse_status": rec["parse_status"],
                      "reference": _reference(m)})
    random.Random(SEED).shuffle(items)
    # Blind: neutral display ids; request ids (which name the model) stay hidden in data only.
    for i, it in enumerate(items):
        it["display_id"] = f"R{i + 1:03d}"
    data = json.dumps(items).replace("</", "<\\/")
    fields = json.dumps(FIELDS)
    return PAGE.replace("__DATA__", data).replace("__FIELDS__", fields).replace(
        "__ROLE__", html.escape(role))


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Review annotation</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#ddd;--acc:#1f5f8b}
@media (prefers-color-scheme: dark){:root{--bg:#161615;--fg:#e9e9e4;--mut:#9a9a92;--card:#1f1f1d;--line:#3a3a36;--acc:#7fb3d9}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
main{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;overflow:auto;max-height:78vh}
pre{white-space:pre-wrap;word-break:break-word;font:12.5px/1.4 ui-monospace,monospace;margin:0}
.ref{border-left:4px solid var(--acc);padding:8px;margin-bottom:10px;white-space:pre-wrap}
.f{margin:8px 0}.f b{display:inline-block;min-width:150px}
label{margin-right:10px;cursor:pointer}button{padding:4px 10px}
.done{color:#2e7d32}.mut{color:var(--mut)}textarea{width:100%;min-height:50px}
</style></head><body>
<header><b>Annotation (__ROLE__)</b>
<button id="prev">&larr; prev</button><span id="pos"></span><button id="next">next &rarr;</button>
<button id="nextTodo">next uncoded</button><span id="progress" class="mut"></span>
<button id="export">Export CSV</button><label>Import CSV <input type="file" id="import" accept=".csv"></label>
</header>
<main><section class="card"><h3>Packet</h3><pre id="packet"></pre></section>
<section class="card"><div class="ref" id="ref"></div><h3>Response <span id="ps" class="mut"></span></h3><pre id="resp"></pre>
<hr><div id="form"></div>
<div class="f"><b>valid_non_target</b><input type="number" min="0" id="valid_non_target" value="0"></div>
<div class="f"><b>invalid_criticism</b><input type="number" min="0" id="invalid_criticism" value="0"></div>
<div class="f"><b>notes</b><textarea id="notes"></textarea></div>
<button id="save">Save code</button> <span id="saved" class="done"></span>
</section></main>
<script>
const ITEMS=__DATA__, FIELDS=__FIELDS__, KEY="ann___ROLE__";
let codes={}; try{codes=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=0;
const form=document.getElementById("form");
for(const [f,opts] of Object.entries(FIELDS)){
  const d=document.createElement("div");d.className="f";d.innerHTML="<b>"+f+"</b>"+opts.map(o=>`<label><input type="radio" name="${f}" value="${o}"> ${o}</label>`).join("");form.appendChild(d)}
function persist(){try{localStorage.setItem(KEY,JSON.stringify(codes))}catch(e){}}
function show(){const it=ITEMS[i];
  document.getElementById("packet").textContent=it.packet;document.getElementById("resp").textContent=it.response;
  document.getElementById("ref").textContent=it.reference;document.getElementById("ps").textContent="("+it.display_id+", parse: "+it.parse_status+")";
  document.getElementById("pos").textContent=(i+1)+" / "+ITEMS.length;
  const c=codes[it.rid]||{};
  for(const f of Object.keys(FIELDS)){document.querySelectorAll(`input[name=${f}]`).forEach(r=>r.checked=(c[f]===r.value))}
  for(const f of ["valid_non_target","invalid_criticism"])document.getElementById(f).value=c[f]??0;
  document.getElementById("notes").value=c.notes||"";
  document.getElementById("saved").textContent=codes[it.rid]?"coded":"";
  document.getElementById("progress").textContent=Object.keys(codes).length+" coded";}
document.getElementById("save").onclick=()=>{const it=ITEMS[i],c={};
  for(const f of Object.keys(FIELDS)){const s=document.querySelector(`input[name=${f}]:checked`);if(!s){alert("missing "+f);return}c[f]=s.value}
  for(const f of ["valid_non_target","invalid_criticism"])c[f]=parseInt(document.getElementById(f).value||"0");
  c.notes=document.getElementById("notes").value;codes[it.rid]=c;persist();show()};
document.getElementById("prev").onclick=()=>{i=Math.max(0,i-1);show()};
document.getElementById("next").onclick=()=>{i=Math.min(ITEMS.length-1,i+1);show()};
document.getElementById("nextTodo").onclick=()=>{const j=ITEMS.findIndex(it=>!codes[it.rid]);if(j>=0){i=j;show()}};
const COLS=["request_id","display_id",...Object.keys(FIELDS),"valid_non_target","invalid_criticism","notes"];
document.getElementById("export").onclick=()=>{const q=v=>'"'+String(v??"").replace(/"/g,'""')+'"';
  const lines=[COLS.join(",")];for(const it of ITEMS){const c=codes[it.rid];if(!c)continue;
  lines.push([it.rid,it.display_id,...COLS.slice(2).map(k=>c[k])].map(q).join(","))}
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\n")],{type:"text/csv"}));
  a.download="annotations___ROLE__.csv";a.click()};
document.getElementById("import").onchange=e=>{const r=new FileReader();r.onload=()=>{
  const rows=r.result.trim().split("\n").slice(1);
  for(const line of rows){const v=[...line.matchAll(/"((?:[^"]|"")*)"/g)].map(m=>m[1].replace(/""/g,'"'));
    const c={};COLS.slice(2).forEach((k,j)=>c[k]=v[j+2]);c.valid_non_target=+c.valid_non_target;c.invalid_criticism=+c.invalid_criticism;codes[v[0]]=c}
  persist();show()};r.readAsText(e.target.files[0])};
show();
</script></body></html>"""


def validate_annotations(ann: pd.DataFrame, records: list[dict]) -> list[str]:
    errors = []
    ok_ids = {r["request_id"] for r in records if r["transport_status"] == "ok"}
    missing = ok_ids - set(ann["request_id"])
    if missing:
        errors.append(f"{len(missing)} collected responses are not annotated")
    extra = set(ann["request_id"]) - ok_ids
    if extra:
        errors.append(f"{len(extra)} annotations do not match a collected response")
    for f, opts in FIELDS.items():
        bad = ann[~ann[f].isin(opts)]
        if len(bad):
            errors.append(f"{f}: invalid values in {list(bad.request_id)[:5]}")
    a = ann[ann.target_asserted == "yes"]
    if (a.tentative_concern == "yes").any():
        errors.append("tentative_concern must be 'no' when target_asserted = yes")
    na = ann[ann.target_asserted != "yes"]
    if ((na.correct_mechanism != "na") | (na.correct_location != "na")).any():
        errors.append("mechanism/location must be 'na' when target is not asserted")
    return errors


def scored_table(role: str, csv_path) -> pd.DataFrame:
    records = load_records(role)
    ann = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    errors = validate_annotations(ann, records)
    if errors:
        raise SystemExit("annotation validation failed:\n" + "\n".join(errors))
    manifest = pd.DataFrame(json.loads(MANIFEST.read_text()))
    manifest = manifest[manifest["role"] == role]  # E1 controls reuse core packet ids
    meta = pd.DataFrame([{k: r.get(k) for k in ("request_id", "packet_id", "model_id", "repeat",
                                                 "transport_status", "parse_status")}
                         for r in records])
    keys = ["packet_id", "case_id", "version", "defect_type", "family"]
    if "condition" in manifest.columns and manifest["condition"].notna().any():
        meta["condition"] = meta["request_id"].str.rsplit("__", n=1).str[-1]
        keys += ["condition"]
        manifest = manifest.drop_duplicates(["packet_id", "condition"])
    else:
        manifest = manifest.drop_duplicates("packet_id")
    df = meta.merge(manifest[keys], on=[k for k in keys if k in meta.columns]).merge(ann.drop(columns=["display_id"]), on="request_id",
                                          how="left")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["page", "score"])
    ap.add_argument("--role", default="final")
    args = ap.parse_args()
    ANN.mkdir(parents=True, exist_ok=True)
    if args.cmd == "page":
        out = ANN / f"annotate_{args.role}.html"
        out.write_text(build_page(args.role))
        print(out)
    else:
        df = scored_table(args.role, ANN / f"annotations_{args.role}.csv")
        out = REPO_ROOT / "results" / f"scored_{args.role}.csv"
        df.to_csv(out, index=False)
        print(out, len(df))
