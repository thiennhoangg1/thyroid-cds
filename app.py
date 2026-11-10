"""Thyroid CDS web app. Standard library only, works offline.

    python3 app.py            ->  http://localhost:8000          (clinician tool)
                                  http://localhost:8000/research  (cohort + model evaluation)

The clinician view lives in src/thyroid_cds/clinic.py. The research Cohort tab reads aggregate stats from data/processed/summary.json, written by
`python -m thyroid_cds.build` (override with THYROID_SUMMARY=/path/to/summary.json).
"""

from __future__ import annotations

import html
import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from thyroid_cds import arms, clinic  # noqa: E402  (stdlib-only modules)

SUMMARY_PATH = Path(os.environ.get("THYROID_SUMMARY", ROOT / "data/processed/summary.json"))
RESULTS_DIR = Path(os.environ.get("THYROID_RESULTS", SUMMARY_PATH.parent / "results"))

TABS = [("overview", "Overview"), ("arm1", "Arm 1 · New patient"), ("arm2", "Arm 2 · On levothyroxine"),
        ("cohort", "Cohort data"), ("results", "Model results")]

ARM1_EXAMPLES = [
    ("Subclinical, TPO+", dict(tsh=7.2, ft4=1.1, tpo="on")),
    ("Overt hypothyroid", dict(tsh=14, ft4=0.7)),
    ("Gray zone, no FT4", dict(tsh=6.1)),
    ("Pregnant", dict(tsh=3.9, ft4=1.2, pregnant="on")),
    ("Suppressed + symptoms", dict(tsh=0.03, ft4=2.4, symptomatic="on")),
]
ARM2_EXAMPLES = [
    ("Under-replaced", dict(tsh=8.4, prev=6.0, dose=75, age=62, weeks=10, outpatient="on")),
    ("Over-replaced", dict(tsh=0.08, prev=0.2, dose=175, age=71, weeks=12, outpatient="on")),
    ("On target, stable", dict(tsh=1.9, prev=2.2, dose=100, age=55, weeks=30, outpatient="on")),
    ("On target, unstable", dict(tsh=3.8, prev=14, dose=50, age=48, weeks=9, outpatient="on")),
    ("Too soon to tell", dict(tsh=7, weeks=3)),
    ("Pregnant", dict(tsh=3, pregnant="on")),
]

ROUTE_LABELS = {k: v[0] for k, v in arms.ARM1_ROUTES.items()}

CSS = """
:root {
  color-scheme: light;
  --bg: #f6f6f4; --surface: #ffffff; --surface-2: #f0f0ed; --border: #e3e2de;
  --text: #16161a; --text-2: #55545e; --muted: #8a8994;
  --accent: #2a78d6; --accent-soft: #e6effb;
  --guideline: #6250d6; --guideline-soft: #eeecfb;
  --model: #2a78d6; --model-soft: #e6effb;
  --review: #b26b00; --review-soft: #fbf1df;
  --ok: #1f8a5b; --ok-soft: #e3f4ec;
  --band: #d6ecdf;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #121214; --surface: #1b1b1e; --surface-2: #242428; --border: #303036;
    --text: #f0efec; --text-2: #c3c2b7; --muted: #8d8c96;
    --accent: #5b9cf0; --accent-soft: #1d2b3f;
    --guideline: #9085e9; --guideline-soft: #27243f;
    --model: #5b9cf0; --model-soft: #1d2b3f;
    --review: #e0a03a; --review-soft: #3a2d17;
    --ok: #3fbf86; --ok-soft: #173326;
    --band: #1e3a2b;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, system-ui, sans-serif; }
a { color: var(--accent); }
header { background: var(--surface); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 2; }
.bar { max-width: 1080px; margin: 0 auto; padding: 0 16px; display: flex; align-items: center; gap: 24px; height: 60px; }
.brand { display: flex; align-items: center; gap: 10px; font-weight: 650; letter-spacing: -.01em; white-space: nowrap; }
.logo { width: 28px; height: 28px; border-radius: 8px; background: var(--accent); color: #fff;
  display: grid; place-items: center; font-size: 13px; font-weight: 700; }
nav { display: flex; gap: 4px; overflow-x: auto; flex: 1; min-width: 0; }
nav a { padding: 7px 12px; border-radius: 8px; color: var(--text-2); text-decoration: none; white-space: nowrap; font-size: 14px; }
nav a:hover { background: var(--surface-2); color: var(--text); }
nav a.on { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
.pill { font-size: 12px; color: var(--text-2); border: 1px solid var(--border); border-radius: 999px; padding: 3px 10px; white-space: nowrap; }
main { max-width: 1080px; margin: 0 auto; padding: 28px 16px 64px; }
h1 { font-size: 28px; letter-spacing: -.02em; margin: 0 0 22px; line-height: 1.2; }
h2 { font-size: 17px; margin: 0 0 14px; letter-spacing: -.01em; }
h3 { font-size: 14px; margin: 0 0 8px; }
.lede { color: var(--text-2); font-size: 16px; margin: 0 0 24px; max-width: 760px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 22px; }
.grid { display: grid; gap: 18px; }
.two { grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); align-items: start; }
.halves { grid-template-columns: 1fr 1fr; }
.four { grid-template-columns: repeat(4, 1fr); }
@media (max-width: 820px) { .two, .halves, .four { grid-template-columns: 1fr; } nav a { padding: 7px 9px; } .pill { display: none; } }
label { display: block; font-size: 13px; color: var(--text-2); margin: 0 0 14px; }
label .hint { color: var(--muted); }
input[type=number] { display: block; width: 100%; margin-top: 5px; padding: 10px 12px; font: inherit; color: var(--text);
  background: var(--surface); border: 1px solid var(--border); border-radius: 9px; }
select { display: block; width: 100%; margin-top: 5px; padding: 10px 12px; font: inherit; color: var(--text);
  background: var(--surface); border: 1px solid var(--border); border-radius: 9px; }
input[type=number]:focus { outline: 2px solid var(--accent); outline-offset: -1px; border-color: transparent; }
.check { display: flex; align-items: center; gap: 9px; color: var(--text); font-size: 14px; margin-bottom: 10px; }
.check input { width: 16px; height: 16px; accent-color: var(--accent); }
button { margin-top: 8px; width: 100%; padding: 11px; border: 0; border-radius: 9px; background: var(--accent); color: #fff;
  font: inherit; font-weight: 600; cursor: pointer; }
button:hover { filter: brightness(1.08); }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 18px; }
.chips span { font-size: 12px; color: var(--muted); align-self: center; margin-right: 2px; }
.chip { font-size: 12.5px; padding: 5px 11px; border-radius: 999px; border: 1px solid var(--border); color: var(--text-2);
  text-decoration: none; background: var(--surface); }
.chip:hover { border-color: var(--accent); color: var(--accent); }
.empty { color: var(--muted); text-align: center; padding: 56px 12px; }
.badge { display: inline-block; font-size: 11.5px; font-weight: 650; letter-spacing: .04em; text-transform: uppercase;
  padding: 3px 9px; border-radius: 6px; }
.t-guideline { color: var(--guideline); background: var(--guideline-soft); }
.t-model { color: var(--model); background: var(--model-soft); }
.t-review { color: var(--review); background: var(--review-soft); }
.t-ok { color: var(--ok); background: var(--ok-soft); }
.result-title { font-size: 24px; font-weight: 680; letter-spacing: -.02em; margin: 10px 0 4px; }
.result-msg { color: var(--text-2); margin: 0 0 18px; }
code { font: 12px ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); }
.path { list-style: none; padding: 0; margin: 0 0 6px; counter-reset: s; }
.path li { display: flex; justify-content: space-between; gap: 12px; padding: 8px 12px; border-radius: 8px; font-size: 14px; color: var(--text-2); }
.path li::before { counter-increment: s; content: counter(s); width: 20px; height: 20px; border-radius: 50%; background: var(--surface-2);
  font-size: 11px; display: grid; place-items: center; flex: none; color: var(--muted); }
.path li span.q { flex: 1; }
.path li b { font-weight: 600; font-size: 12.5px; }
.path li.yes b { color: var(--text); }
.path li.no b { color: var(--muted); font-weight: 500; }
.path li.final { background: var(--surface-2); color: var(--text); font-weight: 600; }
.path li.final::before { content: ""; counter-increment: none; background: var(--accent); width: 8px; height: 8px; margin: 6px; }
.section-label { font-size: 11.5px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); font-weight: 600; margin: 18px 0 8px; }
.meter { height: 10px; border-radius: 6px; background: var(--surface-2); overflow: hidden; margin: 8px 0 6px; }
.meter i { display: block; height: 100%; background: var(--accent); border-radius: 0 4px 4px 0; }
.drivers { display: grid; gap: 6px; }
.drv { display: grid; grid-template-columns: minmax(0, 1fr) 120px 48px; gap: 10px; align-items: center; font-size: 13px; color: var(--text-2); }
.drv b { font-variant-numeric: tabular-nums; text-align: right; font-weight: 600; color: var(--text); }
.drv-bar { position: relative; height: 8px; background: var(--surface-2); border-radius: 4px; }
.drv-bar i { position: absolute; top: 0; height: 100%; border-radius: 4px; }
.drv-bar i.up { left: 50%; background: var(--review); }
.drv-bar i.down { right: 50%; background: var(--ok); }
.figs { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 18px; }
.figs img { width: 100%; height: auto; border-radius: 10px; background: #fff; }
@media (max-width: 820px) { .figs { grid-template-columns: 1fr; } }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.big { font-size: 34px; font-weight: 700; letter-spacing: -.03em; line-height: 1.1; }
.note { color: var(--muted); font-size: 12.5px; }
.gauge { position: relative; height: 34px; margin: 10px 0 4px; }
.gauge .track { position: absolute; top: 12px; left: 0; right: 0; height: 10px; border-radius: 6px; background: var(--surface-2); }
.gauge .band { position: absolute; top: 12px; height: 10px; background: var(--band); }
.gauge .dot { position: absolute; top: 6px; width: 4px; height: 22px; margin-left: -2px; border-radius: 2px; background: var(--text); }
.gauge-axis { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }
.stat .k { font-size: 12.5px; color: var(--text-2); }
.stat .v { font-size: 28px; font-weight: 700; letter-spacing: -.02em; margin-top: 2px; font-variant-numeric: tabular-nums; }
.stat .s { font-size: 12px; color: var(--muted); }
.bars { display: grid; grid-template-columns: max-content 1fr max-content; gap: 8px 12px; align-items: center; font-size: 13.5px; }
.bars .lab { color: var(--text-2); }
.bars .track { height: 14px; background: var(--surface-2); border-radius: 0 4px 4px 0; }
.bars .fill { height: 100%; background: var(--accent); border-radius: 0 4px 4px 0; }
.bars .fill.sup { background: repeating-linear-gradient(45deg, var(--muted) 0 2px, transparent 2px 5px); width: 12px !important; }
.bars .num { font-variant-numeric: tabular-nums; color: var(--text); text-align: right; }
table { border-collapse: separate; border-spacing: 3px; width: 100%; font-size: 13.5px; }
th { font-weight: 600; color: var(--text-2); text-align: left; padding: 6px 8px; font-size: 12.5px; }
td { padding: 9px 8px; border-radius: 6px; text-align: center; font-variant-numeric: tabular-nums; }
td.rowh { text-align: left; color: var(--text-2); }
.flow { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
.flow .node { border: 1px solid var(--border); border-radius: 12px; padding: 16px; background: var(--surface); }
.flow .entry { grid-column: 1 / -1; text-align: center; background: var(--surface-2); }
.flow ol, .card ul { margin: 6px 0 0; padding-left: 20px; color: var(--text-2); font-size: 14px; }
.flow li, .card ul li { margin: 3px 0; }
.steps { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }
@media (max-width: 820px) { .steps { grid-template-columns: 1fr; } }
.steps div { background: var(--surface-2); border-radius: 10px; padding: 12px; font-size: 13px; color: var(--text-2); }
.steps b { display: block; color: var(--text); font-size: 13.5px; margin-bottom: 2px; }
.banner { font-size: 12.5px; color: var(--text-2); background: var(--surface-2); border-radius: 10px; padding: 9px 14px; margin-bottom: 22px; }
"""



def esc(x) -> str:
    return html.escape(str(x))


def fmt(n, pct=False) -> str:
    if n is None:
        return "&lt;11" if not pct else "n/a"
    return f"{n:.0%}" if pct else f"{n:,}"


def load_summary() -> dict | None:
    try:
        return json.loads(SUMMARY_PATH.read_text())
    except (OSError, ValueError):
        return None


def _num(q: dict, key: str) -> float | None:
    v = q.get(key, [""])[0].strip()
    return float(v) if v else None


def _val(x) -> str:
    return "" if x is None else f"{x:g}"


def chips(tab: str, examples) -> str:
    links = "".join(f'<a class="chip" href="/research?{urlencode(dict(tab=tab, **params))}">{esc(name)}</a>'
                    for name, params in examples)
    return f'<div class="chips"><span>Try a case:</span>{links}</div>'


def page(tab: str, body: str, summary: dict | None) -> str:
    nav = "".join(f'<a href="/research?tab={k}" class="{"on" if k == tab else ""}">{v}</a>' for k, v in TABS)
    src = esc(summary["source"]) if summary else "No cohort built"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thyroid CDS</title><style>{CSS}</style></head><body>
<header><div class="bar"><div class="brand"><div class="logo">T</div>Thyroid CDS · Research</div>
<nav>{nav}</nav><span class="pill">Data: {src}</span></div></header>
<main>{body}</main></body></html>"""



def overview(summary: dict | None) -> str:
    stats = ""
    if summary:
        f = summary["funnel"]
        stats = f"""<div class="grid four" style="margin-top:18px">
  {stat("Patients", fmt(f["patients"]))}
  {stat("Patients with a TSH", fmt(f["patients_with_tsh"]))}
  {stat("Arm 1 · new patients", fmt(f["arm1_new"]))}
  {stat("Arm 2 · on levothyroxine", fmt(f["arm2_patients"]))}
</div>"""
    return f"""
<h1>Decision support for thyroid testing &amp; titration</h1>

<div class="grid">
  <div class="card"><h2>How a patient is routed</h2>
    <div class="flow">
      <div class="node entry"><b>TSH result</b> &rarr; already on levothyroxine?</div>
      <div class="node"><span class="badge t-guideline">No</span><h3 style="margin-top:8px">Arm 1 · New patient</h3>
        <ol><li>Pregnancy &rarr; ATA 2017 targets</li><li>Clear-cut labs &rarr; published guideline</li>
        <li>Missing / discordant labs &rarr; order test or clinician review</li>
        <li>Gray zone (TSH 4.5–10, normal FT4) &rarr; 2-year progression risk</li></ol></div>
      <div class="node"><span class="badge t-model">Yes</span><h3 style="margin-top:8px">Arm 2 · On treatment</h3>
        <ol><li>Too soon after a change &rarr; wait</li><li>TSH vs. target &rarr; increase / hold / decrease</li>
        <li>Recheck interval</li><li>Direction only, never a dose amount</li></ol></div>
    </div></div>
</div>

<div class="card" style="margin-top:18px"><h2>Data: MIMIC-III</h2><div class="steps">
  <div><b>1 · Filter</b>Thyroid labs only</div>
  <div><b>2 · Clean</b>Units, "&lt;0.01" values</div>
  <div><b>3 · Link</b>TSH + Free T4, diagnoses</div>
  <div><b>4 · Cohorts</b>New vs. on treatment</div>
  <div><b>5 · Outcomes</b>What happened next</div>
</div>{stats}</div>"""


def stat(k: str, v: str, s: str = "") -> str:
    return f'<div class="card stat"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'


def arm1_tab(q: dict, summary: dict | None) -> str:
    tsh = ft4 = None
    result = '<div class="empty">Pick an example case or enter labs.</div>'
    try:
        if "tsh" in q:
            tsh, ft4 = _num(q, "tsh"), _num(q, "ft4")
            age = _num(q, "age")
            sex = q.get("sex", [""])[0]
            female = {"F": True, "M": False}.get(sex)
            r = arms.arm1(tsh, ft4, "pregnant" in q, "symptomatic" in q, "tpo" in q)
            cox = load_json(RESULTS_DIR / "model/arm1_cox.json")
            if r["risk_2y"] is not None and cox:
                r["mimic_risk_2y"] = arms.arm1_risk_model(cox, tsh, age, female, "tpo" in q)
                r["mimic_model"] = cox
            result = arm1_result(r, summary)
    except (TypeError, ValueError):
        result = '<div class="empty">Please enter a valid TSH.</div>'
    ck = lambda k: "checked" if k in q else ""
    return f"""
<h1>Arm 1 · New or undiagnosed patient</h1>
<div class="grid two">
  <form class="card" method="get" action="/research">
    <input type="hidden" name="tab" value="arm1">
    {chips("arm1", ARM1_EXAMPLES)}
    <label>TSH <span class="hint">uIU/mL</span><input type="number" step="any" min="0" name="tsh" required value="{_val(tsh)}" autofocus></label>
    <label>Free T4 <span class="hint">ng/dL · leave blank if not drawn</span><input type="number" step="any" min="0" name="ft4" value="{_val(ft4)}"></label>
    <label>Age <span class="hint">years · optional</span><input type="number" step="1" min="18" name="age" value="{esc(q.get("age", [""])[0])}"></label>
    <label>Sex <span class="hint">optional</span><select name="sex">{"".join(f'<option value="{v}" {"selected" if q.get("sex", [""])[0] == v else ""}>{t}</option>' for v, t in (("", "Unknown"), ("F", "Female"), ("M", "Male")))}</select></label>
    <label class="check"><input type="checkbox" name="pregnant" {ck("pregnant")}> Pregnant</label>
    <label class="check"><input type="checkbox" name="symptomatic" {ck("symptomatic")}> Hyperthyroid symptoms</label>
    <label class="check"><input type="checkbox" name="tpo" {ck("tpo")}> TPO antibody positive</label>
    <button>Evaluate</button>
  </form>
  <div class="card">{result}</div>
</div>"""


def arm1_result(r: dict, summary: dict | None) -> str:
    steps = r["steps"]
    path = "".join(
        f'<li class="{"yes" if a else "no"}"><span class="q">{esc(s)}</span><b>{"Yes" if a else "No"}</b></li>'
        for s, a in steps) + f'<li class="final"><span class="q">&rarr; {esc(r["title"])}</span></li>'
    kind = {"guideline": "Guideline pathway", "model": "Risk model", "review": "Clinician review", "ok": "No action"}
    risk = ""
    if r["risk_2y"] is not None:
        mimic = ""
        if r.get("mimic_risk_2y") is not None:
            m = r["mimic_model"]
            mimic = (f'<div class="section-label" style="margin-top:18px">Model trained on MIMIC-III · 2-year progression</div>'
                     f'<div class="big">{r["mimic_risk_2y"]:.1%}</div>'
                     f'<div class="meter"><i style="width:{r["mimic_risk_2y"]:.1%}"></i></div>'
                     f'<div class="note">Cox model on {m["train_patients"]:,} outpatients (held-out C-index '
                     f'{m["test_c_index"]:.2f}, {m["test_patients"]} test patients; predicted {m["test_mean_predicted_2y"]:.0%} vs. '
                     f'observed {m["test_observed_km_2y"]:.0%}). Only patients who were retested are included, so this '
                     f'likely overstates risk.</div>')
        risk = (f'<div class="section-label">Published estimate · 2-year progression to overt hypothyroidism</div>'
                f'<div class="big">{r["risk_2y"]:.1%}</div><div class="meter"><i style="width:{r["risk_2y"]:.1%}"></i></div>'
                f'<div class="note">Whickham cohort (Vanderpump 1995), general population.</div>{mimic}')
    return f"""<span class="badge t-{r["tone"]}">{kind[r["tone"]]}</span>
<div class="result-title">{esc(r["title"])}</div>
<p class="result-msg">{esc(r["message"])}</p>
<div class="section-label">Decision path</div><ol class="path">{path}</ol>
{risk}"""


def load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def arm2_tab(q: dict) -> str:
    tsh = weeks = prev = dose = age = None
    result = '<div class="empty">Pick an example case or enter a TSH.</div>'
    model = load_json(RESULTS_DIR / "model/arm2_logreg.json")
    try:
        if "tsh" in q:
            tsh, weeks = _num(q, "tsh"), _num(q, "weeks")
            prev, dose, age = _num(q, "prev"), _num(q, "dose"), _num(q, "age")
            risk = None
            if model and "pregnant" not in q:
                risk = arms.arm2_risk(model, tsh, prev, dose, age, "outpatient" in q)
            result = arm2_result(tsh, arms.arm2(tsh, weeks, "pregnant" in q), risk, model)
    except (TypeError, ValueError):
        result = '<div class="empty">Please enter a valid TSH.</div>'
    return f"""
<h1>Arm 2 · On levothyroxine</h1>
<div class="grid two">
  <form class="card" method="get" action="/research">
    <input type="hidden" name="tab" value="arm2">
    {chips("arm2", ARM2_EXAMPLES)}
    <label>TSH <span class="hint">uIU/mL</span><input type="number" step="any" min="0" name="tsh" required value="{_val(tsh)}" autofocus></label>
    <label>Weeks since last dose change <span class="hint">blank if unknown</span><input type="number" step="any" min="0" name="weeks" value="{_val(weeks)}"></label>
    <label>Previous TSH <span class="hint">uIU/mL · blank if none</span><input type="number" step="any" min="0" name="prev" value="{_val(prev)}"></label>
    <label>Levothyroxine dose <span class="hint">mcg/day</span><input type="number" step="any" min="0" name="dose" value="{_val(dose)}"></label>
    <label>Age <span class="hint">years</span><input type="number" step="1" min="18" name="age" value="{_val(age)}"></label>
    <label class="check"><input type="checkbox" name="outpatient" {"checked" if "outpatient" in q or "tsh" not in q else ""}> Outpatient draw</label>
    <label class="check"><input type="checkbox" name="pregnant" {"checked" if "pregnant" in q else ""}> Pregnant</label>
    <button>Evaluate</button>
  </form>
  <div class="card">{result}</div>
</div>"""


def _gauge_pos(v: float, lo=0.01, hi=100.0) -> float:
    v = min(max(v, lo), hi)
    return 100 * (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))


def risk_block(risk: dict | None, model: dict | None) -> str:
    if not model:
        return '<div class="note" style="margin-top:14px">No trained model found. Run <code>python -m thyroid_cds.train</code>.</div>'
    if risk is None:
        return ""
    p = risk["risk"]
    top = max(abs(c) for _, c in risk["drivers"]) or 1
    rows = "".join(
        f'<div class="drv"><span>{esc(k)}</span><div class="drv-bar"><i class="{"up" if c > 0 else "down"}" '
        f'style="width:{50 * abs(c) / top:.0f}%"></i></div><b>{"+" if c > 0 else "−"}{abs(c):.2f}</b></div>'
        for k, c in risk["drivers"][:4])
    lo, hi = model["target"]
    return f"""<div class="section-label" style="margin-top:22px">Model · chance the next TSH is outside {lo}–{hi}</div>
<div class="big">{p:.0%}</div><div class="meter"><i style="width:{p:.1%}"></i></div>
<div class="note">Logistic regression trained on MIMIC-III (held-out AUROC {model["test_auroc"]:.2f} vs. {model["rule_auroc"]:.2f}
for the guideline rule, {model["test_events"]} test draws). Supports, does not replace, the guideline direction.</div>
<div class="section-label">What moved the estimate (log-odds vs. average patient)</div><div class="drivers">{rows}</div>"""


def arm2_result(tsh: float, r: dict, risk: dict | None = None, model: dict | None = None) -> str:
    lo, hi = arms.TSH_TARGET
    a, b = _gauge_pos(lo), _gauge_pos(hi)
    retest = f"~{r['retest_weeks']:g} weeks" if r["retest_weeks"] < 26 else "6–12 months"
    return f"""<span class="badge t-{r["tone"]}">Suggested direction</span>
<div class="result-title" style="text-transform:capitalize">{esc(r["direction"])}</div>
<p class="result-msg">{esc(r["message"])}</p>
<div class="section-label">TSH {tsh:g} vs. target {lo}–{hi} uIU/mL (log scale)</div>
<div class="gauge" title="TSH {tsh:g} uIU/mL"><div class="track"></div>
  <div class="band" style="left:{a:.1f}%;width:{b - a:.1f}%"></div><div class="dot" style="left:{_gauge_pos(tsh):.1f}%"></div></div>
<div class="gauge-axis"><span>0.01</span><span>0.1</span><span>1</span><span>10</span><span>100</span></div>
<div class="section-label">Recheck TSH in</div><div class="big">{retest}</div>
{risk_block(risk, model)}"""


def cohort_tab(s: dict | None) -> str:
    if not s:
        return f"""<h1>Cohort data</h1><div class="card"><p>No summary found at <code>{esc(SUMMARY_PATH)}</code>.</p>
<p>Build it from MIMIC with:</p><pre><code>python -m thyroid_cds.build --mimic-root data/raw/mimiciii/1.4</code></pre></div>"""
    f, labs, a1, a2 = s["funnel"], s["labs"], s["arm1"], s["arm2"]

    counts = [(ROUTE_LABELS[k], v) for k, v in a1["routes"].items()]
    top = max([v for _, v in counts if v] or [1])
    bars = "".join(
        f'<div class="lab">{esc(name)}</div><div class="track" title="{esc(name)}: {fmt(v)}">'
        f'<div class="fill{" sup" if v is None else ""}" style="width:{0 if v is None else 100 * v / top:.1f}%"></div></div>'
        f'<div class="num">{fmt(v)}</div>' for name, v in sorted(counts, key=lambda c: -(c[1] or 0.5)))

    rows = [("consider increase", "Increase"), ("hold", "Hold"), ("consider decrease", "Decrease")]
    cols = [("rose", "Rose"), ("held", "Held"), ("fell", "Fell")]
    match = {"consider increase": "rose", "hold": "held", "consider decrease": "fell"}
    body = ""
    for rk, rl in rows:
        cells = a2["concordance"][rk]
        total = sum(v for v in cells.values() if v) or 1
        tds = ""
        for ck, _ in cols:
            v = cells[ck]
            share = (v or 0) / total
            border = "box-shadow: inset 0 0 0 2px var(--accent);" if match[rk] == ck else ""
            tds += (f'<td style="background: color-mix(in srgb, var(--accent) {12 + 60 * share:.0f}%, var(--surface));{border}"'
                    f' title="CDS {rl.lower()}, clinician dose {ck}: {fmt(v)}">{fmt(v)}</td>')
        body += f'<tr><td class="rowh">{rl}</td>{tds}</tr>'
    agree = a2["agreement_rate"]

    return f"""
<h1>Cohort data</h1>
<div class="grid four">
  {stat("Patients", fmt(f["patients"]))}
  {stat("Patients with a TSH", fmt(f["patients_with_tsh"]), f"{fmt(labs['tsh_results'])} TSH results")}
  {stat("Arm 1 · new patients", fmt(f["arm1_new"]), f"{fmt(f['arm1_gray_zone'])} in the gray zone")}
  {stat("Arm 2 · on levothyroxine", fmt(f["arm2_patients"]), f"{fmt(a2['events'])} TSH draws")}
</div>
<div class="grid halves" style="margin-top:18px">
  <div class="card"><h2>Where Arm 1 sends new patients</h2><div class="bars">{bars}</div>
</div>
  <div class="card"><h2>Arm 2 vs. what doctors did</h2>
    <table><tr><th>Tool says ↓ / doctor →</th>{"".join(f"<th>{c}</th>" for _, c in cols)}</tr>{body}</table>
    <div class="section-label">Agreement</div><div class="big">{fmt(agree, pct=True)}</div>
    <div class="note">of {fmt(a2["agreement_n"])} draws (outlined cells)</div></div>
</div>
<div class="grid halves" style="margin-top:18px">
  <div class="card"><h2>Limitations</h2><ul>
    <li>Hospital / ICU patients, short follow-up</li>
    <li>Symptoms come from billing codes</li>
    <li>Arm 1 progression label is driven by acute illness (see Model results)</li>
  </ul></div>
  <div class="card"><h2>Next steps</h2><ul>
    <li>Validate Arm 2 model on outpatient data (MIMIC-IV / WashU)</li>
    <li>Test on outpatient data (MIMIC-IV)</li>
    <li>Add symptoms from clinical notes</li>
  </ul></div>
</div>"""



def external_section() -> str:
    ev = load_json(RESULTS_DIR / "external_validation.json")
    if not ev:
        return ""
    a2, a1 = ev["arm2"], ev["arm1"]
    rows = ""
    for m in a2["models"]:
        cal = (f'{m["calibration_slope"]:.2f}' if "calibration_slope" in m else "—")
        cil = (f'{m["calibration_intercept"]:+.2f}' if "calibration_intercept" in m else "—")
        rows += (f'<tr><td style="text-align:left">{esc(m["name"])}</td>'
                 f'<td class="num">{m["auroc"]:.3f} <span class="note">[{m["ci"]["auroc"][0]:.3f}–{m["ci"]["auroc"][1]:.3f}]</span></td>'
                 f'<td class="num">{m["brier"]:.3f}</td><td class="num">{cal}</td><td class="num">{cil}</td></tr>')
    arm1 = ""
    if "c_index" in a1:
        arm1 = (f'<p class="note" style="margin-top:10px">Arm 1 Cox model on {a1["n"]:,} MIMIC-IV outpatients: C-index '
                f'{a1["c_index"]:.2f} (development {a1["dev_c_index"]:.2f}); 2-year risk predicted {a1["mean_predicted_2y"]:.1%} '
                f'vs. observed {a1["observed_km_2y"]:.1%}.</p>')
    return f"""
<div class="card" style="margin-top:18px"><h2>Temporal external validation · {esc(ev["source"])}, {ev["after_year"] + 1}+</h2>
<p class="result-msg">The MIMIC-III models, unchanged, scored on {a2["events"]:,} draws from {a2["patients"]:,} later patients
(only events that cannot overlap MIMIC-III in time). Calibration slope 1 and intercept 0 are perfect.</p>
<table><tr><th>Model</th><th class="num">AUROC [95% CI]</th><th class="num">Brier ↓</th><th class="num">Cal. slope</th>
<th class="num">Cal. intercept</th></tr>{rows}</table>{arm1}</div>
<div class="figs">
  <div class="card"><img src="/fig/ext_arm2_auroc.png" alt="Development vs external AUROC" loading="lazy"></div>
  <div class="card"><img src="/fig/ext_arm2_calibration.png" alt="External calibration" loading="lazy"></div>
</div>"""


def results_tab() -> str:
    r = load_json(RESULTS_DIR / "results.json")
    if not r:
        return """<h1>Model results</h1><div class="card"><p>No results yet. Train with:</p>
<pre><code>python -m thyroid_cds.train</code></pre></div>"""
    a2, a1 = r["arm2"], r["arm1"]
    d = a2["dataset"]
    lo, hi = d["target"]
    rows = "".join(
        f'<tr><td style="text-align:left">{esc(m["name"])}</td>'
        f'<td class="num">{m["auroc"]:.3f} <span class="note">[{m["ci"]["auroc"][0]:.2f}–{m["ci"]["auroc"][1]:.2f}]</span></td>'
        f'<td class="num">{m["auprc"]:.3f}</td><td class="num">{m["brier"]:.3f}</td></tr>' for m in a2["models"])
    rm = a2["rule_misses"]
    tiers = "".join(f'<tr><td style="text-align:left">{k.title()} model risk</td><td class="num">{v["n"]}</td>'
                    f'<td class="num">{v["rate"]:.0%}</td></tr>'
                    for k, v in sorted(rm["tiers"].items(), key=lambda kv: ["low", "middle", "high"].index(kv[0])))
    bands = list(["TSH < 2.5", "TSH 2.5-4.5", "TSH 4.5-10 (gray zone)"])
    base = {b["band"]: b for b in a1["bands"]}
    sens = {x["analysis"]: x["bands"] for x in a1["sensitivity"]}
    km_rows = "".join(
        f'<tr><td style="text-align:left">{esc(b)}</td>'
        f'<td class="num">{base[b]["naive_progression_among_retested"]:.0%}</td>'
        f'<td class="num">{base[b]["km_2y_progression"]:.0%}</td>'
        f'<td class="num">{sens["Both"].get(b, {}).get("km_2y_progression", float("nan")):.0%}</td></tr>'
        for b in bands)
    fig = lambda name, alt: f'<img src="/fig/{name}" alt="{alt}" loading="lazy">'
    missing = ", ".join(d["features_unavailable"]) or "none"
    return f"""
<h1>Model results</h1>
<p class="lede">Arm 2 predicts whether the <b>next</b> TSH ({d["horizon_days"][0]}–{d["horizon_days"][1]} days later) will be
outside {lo}–{hi} uIU/mL, using only what is known at the current draw. Developed on {d["dev_events"]:,} draws
({d["dev_patients"]} patients) with patient-grouped 5-fold CV; evaluated once on a held-out set of
{d["test_events"]:,} draws ({d["test_patients"]} patients) no model ever saw. {d["outcome_rate"]:.0%} of next TSHs were out of range.</p>

<div class="card"><h2>Arm 2 · held-out test performance</h2>
<table><tr><th>Model</th><th class="num">AUROC [95% CI]</th><th class="num">AUPRC</th><th class="num">Brier ↓</th></tr>{rows}</table>
<div class="note" style="margin-top:8px">95% CIs from 1,000 patient-level bootstrap resamples. Features unavailable in this build: {esc(missing)}.</div></div>

<div class="figs">
  <div class="card">{fig("arm2_roc.png", "ROC curves")}</div>
  <div class="card">{fig("arm2_calibration.png", "Calibration curves")}</div>
  <div class="card">{fig("arm2_shap.png", "SHAP summary")}</div>
  <div class="card">{fig("arm2_subgroups.png", "Subgroup AUROC")}</div>
</div>

{external_section()}

<div class="grid halves" style="margin-top:18px">
  <div class="card"><h2>Where the rule says "on target"</h2>
    <p class="result-msg">The guideline rule would hold the dose for {rm["rule_hold_events"]} test draws, yet
    {rm["rule_hold_went_out_of_range"]} of them were out of range at the next check. The model ranks these
    (AUROC {rm["rule_hold_auroc"]:.2f} within this group):</p>
    <table><tr><th>Group</th><th class="num">Draws</th><th class="num">Next TSH out of range</th></tr>{tiers}</table></div>
  <div class="card"><h2>Arm 1 · progression model and its label problem</h2>
    <table><tr><th>First TSH</th><th class="num">Naive</th><th class="num">Kaplan–Meier</th><th class="num">Outpatient, &gt;30 d</th></tr>{km_rows}</table>
    <p class="note" style="margin-top:10px">2-year progression to TSH &gt; 10 or thyroid hormone. In MIMIC-III, most "progression" happens
    within days of an ICU stay and only sick patients are retested, so even normal-TSH patients appear to progress.
    We therefore trained the deployed Cox model only on the cleaned cohort (outpatient, &gt;30 d):
    held-out C-index {a1["deploy_model"]["test_c_index"]:.2f}, HR per doubling of TSH
    {a1["deploy_model"]["hazard_ratios"]["log2_tsh"]:.2f}, 2-year risk predicted {a1["deploy_model"]["test_mean_predicted_2y"]:.0%}
    vs. observed {a1["deploy_model"]["test_observed_km_2y"]:.0%}. The app shows it next to the published estimate.</p></div>
</div>"""


def render(query: str) -> str:
    q = parse_qs(query, keep_blank_values=True)
    tab = q.get("tab", [""])[0]
    if not tab:  # back-compat: ?arm=1 / ?arm=2
        tab = {"1": "arm1", "2": "arm2"}.get(q.get("arm", [""])[0], "overview")
    summary = load_summary()
    body = {"arm1": lambda: arm1_tab(q, summary), "arm2": lambda: arm2_tab(q),
            "cohort": lambda: cohort_tab(summary), "results": results_tab}.get(tab, lambda: overview(summary))()
    return page(tab if tab in dict(TABS) else "overview", body, summary)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path.startswith("/fig/"):
            name = Path(url.path).name
            path = RESULTS_DIR / "figures" / name
            if not name.endswith(".png") or not path.is_file():
                self.send_error(404)
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        q = parse_qs(url.query, keep_blank_values=True)
        model_dir = RESULTS_DIR / "model"
        routes = {
            "/": lambda: ("text/html; charset=utf-8", clinic.shell(clinic.tool_page(q, model_dir), "tool")),
            "/about": lambda: ("text/html; charset=utf-8", clinic.shell(clinic.about_page(model_dir), "about")),
            "/research": lambda: ("text/html; charset=utf-8", render(url.query)),
            "/manifest.webmanifest": lambda: ("application/manifest+json", clinic.manifest()),
            "/icon.svg": lambda: ("image/svg+xml", clinic.ICON_SVG),
            "/sw.js": lambda: ("text/javascript; charset=utf-8", clinic.SERVICE_WORKER),
        }
        if url.path not in routes:
            self.send_error(404)
            return
        ctype, text = routes[url.path]()
        body = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Thyroid Assistant running at http://localhost:{port}  (research views: /research)")
    HTTPServer(("", port), Handler).serve_forever()
