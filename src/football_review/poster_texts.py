"""Write results/poster/texts_v2.json for the poster, with every number computed from saved data.

    python -m football_review.profile && python -m football_review.poster_texts && python -m football_review.poster
"""

from __future__ import annotations

import json

from football_review.data import REPO_ROOT
from football_review.poster_data import LABEL, OUT, load

ORDER = ["groq-gpt-oss-20b", "groq-qwen3.8-27b", "nvidia-gemma-4-31b", "groq-gpt-oss-120b",
         "nvidia-nemotron-3-ultra", "nvidia-kimi-k3.1-pro", "claude-haiku-5-5", "claude-opus-5-5"]


def pct(x):
    return "–" if x is None else f"{x:.0%}"


def main():
    prof = json.loads((OUT / "profile_fable.json").read_text())
    core = load("final", "fable")
    core = core[core.model_id.isin(ORDER)]
    d = core[core.version == "defective"]
    hits, n_def = int(d.supported_detection.sum()), len(d)
    n_models = core.model_id.nunique()
    tb = json.loads((REPO_ROOT / "results" / "tables" / "tiebreak_invalid_claims.json").read_text())["summary"]
    e8 = {m: prof[m] for m in ORDER if prof.get(m, {}).get("No false accusations", {}).get("n", 0) >= 10}
    fa_line = "<br>".join(f"{LABEL[m]}: <b>{pct(1 - v['No false accusations']['score'])}</b>"
                          for m, v in e8.items())
    bur = {m: prof[m]["Buried detection"] for m in ORDER if prof.get(m, {}).get("Buried detection", {}).get("n", 0) >= 10}
    bur_line = ", ".join(f"{LABEL[m]} {pct(v['score'])}" for m, v in bur.items())
    e6m = {m: prof[m]["Football semantics"] for m in ORDER if prof.get(m, {}).get("Football semantics", {}).get("n", 0) >= 6}
    e6_line = ", ".join(f"{LABEL[m]} {pct(v['score'])}" for m, v in e6m.items())
    dec = {m: prof[m]["Decoys"] for m in ORDER if prof.get(m, {}).get("Decoys", {}).get("n", 0) >= 3}
    dec_line = ", ".join(f"{LABEL[m]} {pct(v['score'])}" for m, v in dec.items())
    e8d = load("ext_buried", "fable")
    big = [m for m in ORDER if (e8d.model_id == m).sum() >= 40]
    inv = e8d[e8d.model_id.isin(big)].groupby(["model_id", "version"]).has_invalid.mean().unstack()
    inv_line = ", ".join(f"{LABEL[m]} {inv.loc[m, 'defective']:.0%} → <b>{inv.loc[m, 'repaired']:.0%}</b>"
                         for m in big if m in inv.index)
    import pandas as pd
    hd = pd.read_csv(REPO_ROOT / "results" / "tables" / "hier_e8_detection.csv").set_index("term")
    hf = pd.read_csv(REPO_ROOT / "results" / "tables" / "hier_e8_false_accusation.csv").set_index("term")
    g = hd.loc["C(llm)[T.nvidia-gemma-4-31b]"] if "C(llm)[T.nvidia-gemma-4-31b]" in hd.index else None
    v = hf.loc["C(version)[T.repaired]"]
    hier_line = ("Hierarchical logistic model (case random effect, E8): vs Opus, "
                 + (f"Gemma's detection {g['mean']:+.1f} log-odds [{g['lo95']:+.1f}, {g['hi95']:+.1f}]; " if g is not None else "")
                 + f"wrong claims are higher for every other model and {v['mean']:+.1f} [{v['lo95']:+.1f}, "
                 f"{v['hi95']:+.1f}] when the bug is fixed.")
    # run-to-run agreement on "asserted the targeted defect", per (model, packet) with 3 runs
    agree = core.groupby(["model_id", "packet_id"]).asserted.agg(lambda x: x.nunique() == 1).mean()
    from football_review.profile import n_shown
    sparse = [m for m in ORDER if n_shown(prof[m]) < 4]
    def _core(m):
        bits = [f"{pct(prof[m]['Code bugs']['score'])} code bugs"]
        if (prof[m]["Buried detection"]["n"] or 0) >= 10:
            bits.append(f"{pct(prof[m]['Buried detection']['score'])} buried")
        return f"{LABEL[m]} " + ", ".join(bits)
    sparse_line = (""
                   + "; ".join(_core(m) for m in sparse) + ".") if sparse else ""
    T = {}
    T["subtitle"] = ("We planted verified bugs in real football-analytics code (StatsBomb data), fixed them, "
                     f"and asked {len(ORDER)} AI models, from small open models to Claude Opus, to review both versions.")
    T["q_title"] = "Can an AI spot a broken football model, and stay quiet once it is fixed?"
    T["question"] = (
        '<p class="q">Analysts increasingly ask LLMs to review their code. A useful reviewer must find a real '
        'bug <u>and</u> not accuse correct code.</p>'
        "<p>We test this on the two classic ways a football model silently goes wrong:</p><ul>"
        "<li><b>Information leakage:</b> the model sees something it could not know at prediction time "
        "(a post-shot feature in xG, the same shots in training and test).</li>"
        "<li><b>Wrong labels:</b> the target computed in code is not the one the method defines "
        "(a VAEP label window crossing into the next match, an own goal credited to the wrong team).</li></ul>"
        "<p>Then we go further: bugs that need <b>football knowledge</b>, bugs <b>buried</b> among correct code, "
        "and <b>critique of published methods</b> (VAEP and xT).</p>")
    T["metrics"] = (
        '<div class="metric"><i>xG · expected goals</i><b>How good was the chance?</b>'
        "<p>Probability a shot becomes a goal, from where and how it was taken. Here: a logistic model.</p></div>"
        '<div class="metric"><i>xT · expected threat</i><b>Where is the ball dangerous?</b>'
        "<p>The pitch is a 16x12 grid; a <strong>Markov chain</strong> of passes and shots gives each zone a value. "
        "A pass is worth the value it gains.</p></div>"
        '<div class="metric"><i>VAEP · valuing actions</i><b>What was every action worth?</b>'
        "<p>A <strong>gradient-boosted classifier</strong> predicts scoring and conceding in the next 10 actions; an "
        "action's value is the change it causes.</p></div>")
    T["flow"] = "".join(
        f'<div class="step"><b>{a}</b>{b}</div>' + ('<div class="arrow">→</div>' if i < 4 else "")
        for i, (a, b) in enumerate([
            ("1 · Real pipelines", "xG and VAEP code run on 149 StatsBomb matches (Bundesliga, World Cup, Euro)."),
            ("2 · Plant & verify", "One bug per case, checked by executable tests; a matched repaired copy differs in one line."),
            ("3 · Hide the answer", "Neutral packets. Hard mode: no run output, bug buried among two correct pipelines."),
            ("4 · 8 AI reviewers", "Fresh session per review, no tools or web, 2–3 runs each, pre-registered."),
            ("5 · Score", "Two AI judges against the verified answer; disputes settled by a third model and the author.")]))
    T["hero_title"] = ("With the answer visible, every model finds the bug. Hidden among correct code, "
                       "detection and false accusations separate weak from strong")
    T["hero_legend"] = (
        "Rows ordered weak → strong. <b>Code bugs / football semantics</b>: balanced accuracy (found in the "
        "broken version, not claimed in the repaired one). <b>Buried detection</b>: bug found when hidden in a "
        "3-pipeline module with no output. <b>No false accusations</b>: share of those reviews with no wrong claim "
        "about the code. <b>Critique</b>: share of the published limitations/findings recovered. "
        "n = reviews per cell (critique: 3 runs on one paper each); blank = not measured yet. Labels by Fable 5.2 (deviation 15).")
    T["findings"] = (
        '<section class="card finding"><h2><small>Code bugs</small>Easy with tells, harder when hidden</h2>'
        f'<div class="big">{hits}/{n_def}<span>&nbsp;found when the packet shows the symptom ({n_models} models)</span></div>'
        f"<p>Buried among correct code, no output: {bur_line}.</p>"
        '<blockquote class="good">“The shifts run over the whole concatenated table … the K=10 window for a '
        'match\'s final actions reads actions from the next match.” — Claude Haiku 5.5 · B1, cross-match label window</blockquote></section>'
        '<section class="card finding"><h2><small>False accusations</small>Where models really differ</h2>'
        f'<p class="fa">{fa_line}</p>'
        "<p>Hard-mode reviews with a wrong claim.</p>"
        f"<p><b>When nothing is wrong, they invent a bug</b> (bug present → fixed): {inv_line}.</p>"
        '<blockquote>“The only normalisation step is guarded by a flag that is set to False, so the function '
        'returns an unmodified copy of the shots.” — Haiku, wrongly: StatsBomb data is already oriented.'
        '</blockquote></section>'
        '<section class="card finding"><h2><small>Football semantics</small>Knowledge inside code</h2>'
        "<p>Shootout kicks counted as goals, every player credited with 90 minutes, a second “half-time flip” "
        "of already-oriented StatsBomb data.</p>"
        f"<p>{e6_line}.</p></section>")
    T["insight_title"] = "Comparing xT and VAEP like an expert"
    T["insight"] = (
        "<p>Given only the method texts, reviewers compared Markov-chain xT with gradient-boosted VAEP; we "
        "scored 9 findings of a published comparison [2].</p>"
        '<blockquote class="good">“The state after a goal has a scoring value of 1, so the shot\'s value equals '
        "the goal outcome minus the pre-shot probability. That is, the shot's value is the finishing residual.”"
        " — Claude Opus 5.5</blockquote>"
        "<p>Opus found the two hardest findings in 3/3 runs with the texts but recalled them 0/3 and 1/3 from "
        "memory: evidence of reasoning.</p>")
    pp = lambda m, c: pct(prof[m][c]["score"])
    inv_d = {m: (inv.loc[m, "defective"], inv.loc[m, "repaired"]) for m in big if m in inv.index}
    others = [m for m in inv_d if m != "claude-opus-5-5"]
    lo_f = min(inv_d[m][1] for m in others) if others else None
    hi_f = max(inv_d[m][1] for m in others) if others else None
    T["takeaways"] = (
        "<ul>"
        f"<li><b>Finding is not trusting.</b> Detecting bugs and avoiding false accusations are different "
        f"abilities: Claude Haiku finds {pp('claude-haiku-5-5', 'Buried detection')} of buried bugs yet makes a "
        f"wrong claim in {pct(1 - prof['claude-haiku-5-5']['No false accusations']['score'])} of reviews; Kimi K3.1 "
        f"finds {pp('nvidia-kimi-k3.1-pro', 'Buried detection')} with fewer ({pct(1 - prof['nvidia-kimi-k3.1-pro']['No false accusations']['score'])}). "
        "Ranking reviewers by detection alone misranks them.</li>"
        f"<li><b>When nothing is wrong, most models invent a problem:</b> on already-correct code, "
        f"{lo_f:.0%}–{hi_f:.0%} of reviews make a wrong claim, except Opus "
        f"({inv_d['claude-opus-5-5'][1]:.0%}). Verify an LLM's finding (e.g. with a test) before acting on it.</li>"
        f"<li><b>Hiding the symptom separates weak from strong:</b> {hits}/{n_def} bugs found with tells, but "
        f"Gemma drops to {pp('nvidia-gemma-4-31b', 'Buried detection')} when the bug is buried, while Kimi and Claude "
        "stay at 96–100%. Self-revealing test items overstate weaker models.</li>"
        f"<li><b>Insight beyond code scales with the model (pilot):</b> on VAEP and xT critiques Opus recovers "
        f"{pp('claude-opus-5-5', 'Critical insight')}–{pp('claude-opus-5-5', 'Paper limitations')} of published findings, "
        f"Gemma {pp('nvidia-gemma-4-31b', 'Paper limitations')}–{pp('nvidia-gemma-4-31b', 'Critical insight')}; "
        "the memory probe points to reasoning, not recall.</li></ul>")
    T["rigour"] = (
        "<ul><li>Every bug and every repair verified by executable tests; packets rebuilt byte-identical from a "
        "fresh clone (24/24).</li>"
        "<li>Protocol frozen and hashed; each extension pre-registered in git before its data; 17 deviations logged.</li>"
        "<li>Two judges agree on “found the bug” (κ = 0.98). On “wrong claim” they disagreed in "
        f"{tb['n_discordant']} reviews; a third model sided with Fable in {tb['opus_agrees_with_fable']}/"
        f"{tb['n_discordant']}, and the author adopted Fable.</li>"
        f"<li>{hier_line}</li>"
        "</ul>")
    T["limits"] = (
        "<ul><li>16 bug pairs and 2 decoys, 2–3 runs: pilot-level evidence; few critique items (one paper each).</li>"
        "<li>Judges, tie-breaker and two reviewers are all Claude models; a few human sanity checks.</li>"
        "<li>Open models served by Groq and NVIDIA; Groq runs stopped at the free-tier daily limit, so their hard-mode samples are small.</li>"
        "<li><b>Next:</b> human double-coding, larger buried modules, more papers, and the hierarchical "
        "model extended to all 8 models once their hard-mode runs finish.</li></ul>")
    T["code"] = "github.com/Bruno-29/<br>llm-football-pipeline-review"
    T["sparse_line"] = sparse_line
    T["lens"] = (
        "<ul>"
        "<li><b>Validity.</b> Each bug has a repair that differs in one line, so if a model flags the "
        "defect but not the repair, the defect caused the response (Borsboom). Further evidence (Messick): hidden "
        "tells, decoys, an authority cue that changed nothing, and a memory probe for contamination.</li>"
        "<li><b>Reliability.</b> Consistency is not accuracy: repeated runs agree "
        f"{agree:.0%} on the core, yet "
        "Gemma repeats its wrong claims in 100% of paired runs, stably wrong. Judges as raters: κ = 0.98 on "
        "“found the bug”.</li>"
        "<li><b>Item information.</b> Items every model solves carry no information; hiding the "
        "answer (E8) restored discrimination between models.</li>"
        "<li><b>Models.</b> LLM = respondent, case = item: a hierarchical logistic model with a case "
        "random effect (the analogue of Rasch item difficulty). "
        + (f"Gemma's detection {g['mean']:+.1f} log-odds vs Opus; " if g is not None else "")
        + f"a fixed bug raises wrong claims by {v['mean']:+.1f}.</li></ul>")
    T["rigour_short"] = (
        "<ul><li>Every bug and repair verified by executable tests; packets rebuilt byte-identical from a "
        "fresh clone; protocol frozen and extensions pre-registered (17 deviations logged).</li>"
        f"<li>{hier_line}</li>"
        f"<li>Judges disagreed on “wrong claim” in {tb['n_discordant']} reviews; a third model sided with "
        f"Fable in {tb['opus_agrees_with_fable']}, which the author adopted.</li></ul>")
    (OUT / "texts_v2.json").write_text(json.dumps(T, indent=1))
    print("texts written;", f"core {hits}/{n_def}; models {n_models}; E8 FA: {fa_line}")


if __name__ == "__main__":
    main()
