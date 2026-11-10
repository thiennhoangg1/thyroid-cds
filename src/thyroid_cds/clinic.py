"""Clinician-facing view: one screen, plain language, accessible. Standard library only.

The research views (cohort statistics, model evaluation) live at /research in app.py;
this module is what doctors and nurses see at /.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from urllib.parse import urlencode

from . import arms

APP_NAME = "Thyroid Assistant"
CURRENT_PAGE = ' aria-current="page"'
CURRENT_TRUE = ' aria-current="true"'

EXAMPLES = {
    "new": [
        ("Borderline TSH, TPO+", dict(tsh=7.2, ft4=1.1, tpo="on", age=55, sex="F")),
        ("High TSH, low Free T4", dict(tsh=14, ft4=0.7)),
        ("Borderline, no Free T4", dict(tsh=6.1)),
    ],
    "treated": [
        ("On target, stable", dict(tsh=1.9, prev=2.2, dose=100, age=55, weeks=30)),
        ("On target, unstable", dict(tsh=3.8, prev=14, dose=50, age=48, weeks=9)),
        ("TSH high", dict(tsh=8.4, prev=6.0, dose=75, age=62, weeks=10)),
        ("Recent dose change", dict(tsh=7, weeks=3)),
    ],
}

# Plain-language headline for each Arm 2 direction.
ARM2_HEADLINES = {
    "hold": ("Continue current dose", "ok"),
    "consider increase": ("Consider increasing the dose", "act"),
    "consider decrease": ("Consider decreasing the dose", "act"),
    "wait": ("Wait — too soon to judge", "review"),
    "review": ("Pregnancy: follow ATA 2017 targets", "guide"),
}
# Clinician wording for each Arm 1 route (the research app shows the technical version).
ARM1_MESSAGES = {
    "pregnancy_ata": "Use trimester-specific ATA 2017 TSH targets. No risk model is used in pregnancy.",
    "guideline_overt_hypo": "Meets criteria for overt hypothyroidism. Follow ATA/AACE treatment guidance.",
    "guideline_suppressed": "Suppressed TSH with symptoms. Evaluate for hyperthyroidism per ATA guidance.",
    "suppressed_asymptomatic": "Low TSH without symptoms. Needs clinician review.",
    "gray_zone_needs_ft4": "TSH is mildly raised. Order a Free T4 before deciding.",
    "discordant_review": "High TSH with high Free T4 can mean assay interference. Needs clinician review.",
    "gray_zone": "Mildly raised TSH with normal Free T4. Treat-or-watch is a judgement call; the risk below can help.",
    "no_action": "TSH is not in an actionable range. No thyroid action needed.",
}
# Plain phrases for the model's inputs, used in "main factor" sentences.
DRIVER_PHRASES = {
    "TSH above target (log distance)": "today’s TSH is above target",
    "TSH below target (log distance)": "today’s TSH is below target",
    "Previous TSH off target (log distance)": "the previous TSH was off target",
    "Levothyroxine dose": "the current dose",
    "Age": "age",
    "Outpatient draw": "where the test was drawn",
}
TONE_LABEL = {"ok": "No change needed", "act": "Action suggested", "review": "Clinician review",
              "guide": "Follow guideline", "model": "Risk estimate"}
ARM1_TONE = {"guideline": "guide", "review": "review", "model": "model", "ok": "ok"}

CSS = """
:root {
  color-scheme: light;
  --bg: #f4f5f7; --surface: #ffffff; --surface-2: #eef0f3; --border: #d5d9e0;
  --text: #14181f; --text-2: #3f4753; --muted: #5d6673;
  --accent: #1f5fbf; --accent-text: #ffffff; --accent-soft: #e5eefb;
  --ok: #17703f; --ok-soft: #e2f3e9; --act: #1f5fbf; --act-soft: #e5eefb;
  --review: #8a4b00; --review-soft: #fbefdc; --guide: #5b3fc4; --guide-soft: #eeeafc;
  --focus: #f0a400; --error: #b42318;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --bg: #0f1115; --surface: #181b21; --surface-2: #22262e; --border: #353b46;
    --text: #f1f3f6; --text-2: #c9ced6; --muted: #a3abb7;
    --accent: #6ea8ff; --accent-text: #0b1220; --accent-soft: #1b2a42;
    --ok: #5fd394; --ok-soft: #15301f; --act: #6ea8ff; --act-soft: #1b2a42;
    --review: #f2b45c; --review-soft: #352612; --guide: #ab9bff; --guide-soft: #262040;
    --error: #ff8a80;
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 17px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, system-ui, sans-serif; }
a { color: var(--accent); }
:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; border-radius: 6px; }
.skip { position: absolute; left: -9999px; }
.skip:focus { left: 16px; top: 12px; background: var(--surface); padding: 8px 14px; z-index: 10; }
header { background: var(--surface); border-bottom: 1px solid var(--border); }
.bar { max-width: 980px; margin: 0 auto; padding: 0 16px; height: 64px; display: flex; align-items: center; gap: 16px; }
.brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 19px; text-decoration: none; color: var(--text); }
.logo { width: 34px; height: 34px; border-radius: 10px; background: var(--accent); color: var(--accent-text);
  display: grid; place-items: center; font-size: 16px; font-weight: 800; }
.bar nav { margin-left: auto; display: flex; gap: 4px; }
.bar nav a { padding: 10px 14px; border-radius: 10px; text-decoration: none; color: var(--text-2); min-height: 44px; display: inline-flex; align-items: center; }
.bar nav a[aria-current] { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 26px; line-height: 1.25; margin: 4px 0 6px; }
.sub { color: var(--text-2); margin: 0 0 22px; }
.seg { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 0 0 22px; }
.seg a { display: block; padding: 16px 18px; border: 2px solid var(--border); border-radius: 14px; background: var(--surface);
  text-decoration: none; color: var(--text); min-height: 44px; }
.seg a b { display: block; font-size: 17px; }
.seg a span { color: var(--muted); font-size: 15px; }
.seg a[aria-current] { border-color: var(--accent); background: var(--accent-soft); }
.layout { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: 20px; align-items: start; }
@media (max-width: 760px) { .layout { grid-template-columns: 1fr; } .seg { grid-template-columns: 1fr; } }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 22px; }
fieldset { border: 0; padding: 0; margin: 0; }
legend { font-weight: 700; font-size: 18px; margin-bottom: 12px; padding: 0; }
.field { margin: 0 0 16px; }
.field label { display: block; font-weight: 600; margin-bottom: 6px; }
.hint { display: block; color: var(--muted); font-size: 14.5px; font-weight: 400; margin-top: 2px; }
input[type=number], select { width: 100%; min-height: 48px; padding: 10px 14px; font: inherit; color: var(--text);
  background: var(--surface); border: 2px solid var(--border); border-radius: 10px; }
input[type=number]:focus, select:focus { border-color: var(--accent); }
.unit { display: flex; align-items: center; gap: 10px; }
.unit span { color: var(--muted); white-space: nowrap; font-size: 15px; }
.check { display: flex; align-items: flex-start; gap: 12px; padding: 10px 0; min-height: 44px; cursor: pointer; }
.check input { width: 22px; height: 22px; margin-top: 2px; accent-color: var(--accent); flex: none; }
details.more { border-top: 1px solid var(--border); margin-top: 8px; padding-top: 8px; }
details summary { cursor: pointer; min-height: 44px; display: flex; align-items: center; font-weight: 600; color: var(--accent); }
.btn { width: 100%; min-height: 52px; margin-top: 16px; border: 0; border-radius: 12px; background: var(--accent);
  color: var(--accent-text); font: inherit; font-weight: 700; font-size: 18px; cursor: pointer; }
.btn:hover { filter: brightness(1.07); }
.reset { display: inline-block; margin-top: 12px; color: var(--text-2); }
.result { min-height: 200px; }
.empty { color: var(--muted); text-align: center; padding: 48px 8px; }
.tag { display: inline-block; font-size: 13px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase;
  padding: 4px 10px; border-radius: 8px; }
.t-ok { color: var(--ok); background: var(--ok-soft); } .t-act { color: var(--act); background: var(--act-soft); }
.t-review { color: var(--review); background: var(--review-soft); } .t-guide { color: var(--guide); background: var(--guide-soft); }
.t-model { color: var(--act); background: var(--act-soft); }
.headline { font-size: 28px; line-height: 1.2; font-weight: 750; margin: 12px 0 8px; outline: none; }
.why { color: var(--text-2); margin: 0 0 18px; }
.facts { display: grid; gap: 12px; margin: 0 0 8px; }
.fact { background: var(--surface-2); border-radius: 12px; padding: 14px 16px; }
.fact .k { font-size: 14px; color: var(--muted); font-weight: 600; }
.fact .v { font-size: 22px; font-weight: 750; margin-top: 2px; }
.fact .s { font-size: 15px; color: var(--text-2); margin-top: 2px; }
.meter { height: 10px; background: var(--border); border-radius: 6px; overflow: hidden; margin-top: 8px; }
.meter i { display: block; height: 100%; background: var(--accent); }
ol.path { margin: 8px 0 0; padding-left: 22px; color: var(--text-2); }
ol.path li { margin: 4px 0; }
.error { color: var(--error); font-weight: 600; }
.examples { margin-top: 20px; color: var(--muted); font-size: 15px; }
.examples a { display: inline-block; margin: 4px 8px 4px 0; padding: 8px 12px; border: 1px solid var(--border);
  border-radius: 999px; text-decoration: none; color: var(--text-2); min-height: 40px; }
footer { max-width: 980px; margin: 0 auto; padding: 0 16px 40px; color: var(--muted); font-size: 14.5px; }
.prose { max-width: 680px; } .prose p, .prose li { color: var(--text-2); }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def _num(q: dict, key: str) -> float | None:
    v = q.get(key, [""])[0].strip()
    return float(v) if v else None


def _val(q: dict, key: str) -> str:
    return esc(q.get(key, [""])[0])


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def shell(body: str, current: str) -> str:
    nav = "".join(
        f'<a href="{href}"{CURRENT_PAGE if key == current else ""}>{label}</a>'
        for key, href, label in (("tool", "/", "Assistant"), ("about", "/about", "About")))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{APP_NAME}</title>
<meta name="theme-color" content="#1f5fbf">
<meta name="description" content="Decision support for thyroid testing and levothyroxine titration.">
<link rel="manifest" href="/manifest.webmanifest"><link rel="icon" href="/icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/icon.svg"><meta name="apple-mobile-web-app-capable" content="yes">
<style>{CSS}</style></head><body>
<a class="skip" href="#main">Skip to main content</a>
<header><div class="bar"><a class="brand" href="/"><span class="logo" aria-hidden="true">T</span>{APP_NAME}</a>
<nav aria-label="Main">{nav}</nav></div></header>
<main id="main">{body}</main>
<footer><p>Decision support only. It never recommends a dose and does not replace clinical judgement.
Follow local protocols and the ATA/AACE guidelines.</p></footer>
<script>
  var r = document.getElementById("result-title"); if (r && location.search) r.focus();
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(function () {{}});
</script>
</body></html>"""


# --------------------------------------------------------------------------- forms
def _field(name, label, q, hint="", unit="", step="any", required=False, minv="0") -> str:
    hid = f"{name}-hint"
    hint_html = f'<span class="hint" id="{hid}">{hint}</span>' if hint else ""
    unit_html = f'<span aria-hidden="true">{unit}</span>' if unit else ""
    req = " required" if required else ""
    desc = f' aria-describedby="{hid}"' if hint else ""
    return (f'<div class="field"><label for="{name}">{label}{hint_html}</label>'
            f'<div class="unit"><input type="number" inputmode="decimal" id="{name}" name="{name}" step="{step}" '
            f'min="{minv}" value="{_val(q, name)}"{req}{desc}>{unit_html}</div></div>')


def _check(name, label, q) -> str:
    return (f'<label class="check"><input type="checkbox" name="{name}"{" checked" if name in q else ""}>'
            f'<span>{label}</span></label>')


def _sex(q) -> str:
    cur = q.get("sex", [""])[0]
    opts = "".join(f'<option value="{v}"{" selected" if cur == v else ""}>{t}</option>'
                   for v, t in (("", "Not specified"), ("F", "Female"), ("M", "Male")))
    return f'<div class="field"><label for="sex">Sex</label><select id="sex" name="sex">{opts}</select></div>'


def new_form(q) -> str:
    return f"""<form class="card" method="get" action="/" novalidate>
<input type="hidden" name="pt" value="new">
<fieldset><legend>Lab results</legend>
{_field("tsh", "TSH", q, unit="mIU/L", required=True)}
{_field("ft4", "Free T4", q, hint="Leave blank if not drawn", unit="ng/dL")}
</fieldset>
<fieldset><legend>Clinical context</legend>
{_check("pregnant", "Pregnant or planning pregnancy", q)}
{_check("symptomatic", "Hyperthyroid symptoms (palpitations, tremor, weight loss)", q)}
{_check("tpo", "TPO antibodies positive", q)}
</fieldset>
<details class="more"{" open" if _val(q, "age") or _val(q, "sex") else ""}>
<summary>More details (optional, improves the estimate)</summary>
{_field("age", "Age", q, unit="years", step="1", minv="18")}
{_sex(q)}
</details>
<button class="btn" type="submit">Get recommendation</button>
<a class="reset" href="/?pt=new">Clear form</a>
</form>"""


def treated_form(q) -> str:
    return f"""<form class="card" method="get" action="/" novalidate>
<input type="hidden" name="pt" value="treated">
<fieldset><legend>Lab results</legend>
{_field("tsh", "Today’s TSH", q, unit="mIU/L", required=True)}
{_field("prev", "Previous TSH", q, hint="Most recent earlier result, if known", unit="mIU/L")}
{_field("weeks", "Weeks since last dose change", q, hint="Leave blank if unknown", unit="weeks")}
</fieldset>
<fieldset><legend>Clinical context</legend>
{_check("pregnant", "Pregnant or planning pregnancy", q)}
{_check("inpatient", "Drawn during a hospital stay", q)}
</fieldset>
<details class="more"{" open" if _val(q, "dose") or _val(q, "age") else ""}>
<summary>More details (optional, improves the estimate)</summary>
{_field("dose", "Current levothyroxine dose", q, unit="mcg/day")}
{_field("age", "Age", q, unit="years", step="1", minv="18")}
</details>
<button class="btn" type="submit">Get recommendation</button>
<a class="reset" href="/?pt=treated">Clear form</a>
</form>"""


# --------------------------------------------------------------------------- results
def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _risk_words(p: float) -> str:
    n = round(1 / p) if p > 0 else 0
    return f"about 1 in {n}" if 2 <= n <= 20 else ("more likely than not" if p >= 0.5 else "low")


def treated_result(q, model: dict | None) -> str:
    tsh, weeks = _num(q, "tsh"), _num(q, "weeks")
    prev, dose, age = _num(q, "prev"), _num(q, "dose"), _num(q, "age")
    if tsh is None or tsh <= 0 or (prev is not None and prev <= 0):
        raise ValueError
    pregnant = "pregnant" in q
    r = arms.arm2(tsh, weeks, pregnant)
    headline, tone = ARM2_HEADLINES[r["direction"]]
    retest = f"In about {r['retest_weeks']:g} weeks" if r["retest_weeks"] < 26 else "In 6–12 months"
    facts = [("Recheck TSH", retest, "")]
    lo, hi = arms.TSH_TARGET
    facts.append(("Today’s TSH", f"{tsh:g} mIU/L", f"Target {lo}–{hi} mIU/L"))
    detail = ""
    if model and not pregnant:
        risk = arms.arm2_risk(model, tsh, prev, dose, age, "inpatient" not in q)
        p = risk["risk"]
        top = next((k for k, c in risk["drivers"] if c > 0), None)
        reason = (f"Main factor raising it: {DRIVER_PHRASES.get(top, top)}." if top
                  else "No factor is raising it above average.")
        facts.append(("Chance the next TSH is out of range", f"{p:.0%}",
                      f"{_cap(_risk_words(p))}. {reason}"
                      f'<div class="meter" role="img" aria-label="{p:.0%} risk"><i style="width:{p:.0%}"></i></div>'))
        rows = "".join(f"<li>{esc(_cap(DRIVER_PHRASES.get(k, k)))}: {'raises' if c > 0 else 'lowers'} the estimate</li>"
                       for k, c in risk["drivers"][:4] if abs(c) >= 0.05)
        detail = (f"<details><summary>How the estimate was made</summary><p class=\"why\">A model trained on "
                  f"MIMIC-III hospital records and checked on later MIMIC-IV patients. It supports, and never "
                  f"overrides, the guideline direction above.</p><ol class=\"path\">{rows}</ol></details>")
    return _result_card(TONE_LABEL[tone], tone, headline, r["message"], facts, detail)


def new_result(q, cox: dict | None) -> str:
    tsh, ft4, age = _num(q, "tsh"), _num(q, "ft4"), _num(q, "age")
    if tsh is None or tsh <= 0:
        raise ValueError
    r = arms.arm1(tsh, ft4, "pregnant" in q, "symptomatic" in q, "tpo" in q)
    tone = ARM1_TONE[r["tone"]]
    facts = [("TSH", f"{tsh:g} mIU/L", "Free T4 " + (f"{ft4:g} ng/dL" if ft4 is not None else "not drawn"))]
    if r["risk_2y"] is not None:
        facts.append(("2-year chance of progressing to overt hypothyroidism", f"{r['risk_2y']:.0%}",
                      "Published population estimate (Whickham study)."))
        if cox:
            sex = q.get("sex", [""])[0]
            p = arms.arm1_risk_model(cox, tsh, age, {"F": True, "M": False}.get(sex), "tpo" in q)
            facts.append(("Estimate from hospital records", f"{p:.0%}",
                          "May overstate risk: hospital patients are retested when unwell."))
    path = "".join(f"<li>{esc(s)} <b>{'Yes' if a else 'No'}</b></li>" for s, a in r["steps"])
    detail = f'<details><summary>How this was decided</summary><ol class="path">{path}</ol></details>'
    return _result_card(TONE_LABEL[tone], tone, r["title"], ARM1_MESSAGES.get(r["route"], r["message"]), facts, detail)


def _result_card(label, tone, headline, message, facts, detail) -> str:
    items = "".join(f'<div class="fact"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>'
                    f'{f"<div class=s>{s}</div>" if s else ""}</div>' for k, v, s in facts)
    return f"""<span class="tag t-{tone}">{esc(label)}</span>
<h2 class="headline" id="result-title" tabindex="-1">{esc(headline)}</h2>
<p class="why">{esc(message)}</p>
<div class="facts">{items}</div>
{detail}"""


# --------------------------------------------------------------------------- pages
def tool_page(q: dict, model_dir: Path) -> str:
    pt = q.get("pt", [""])[0]
    seg = "".join(
        f'<a href="/?pt={k}"{CURRENT_TRUE if pt == k else ""}><b>{t}</b><span>{s}</span></a>'
        for k, t, s in (("new", "Not on thyroid medication", "New or undiagnosed patient"),
                        ("treated", "On levothyroxine", "Dose and recheck timing")))
    head = (f'<h1>Thyroid test review</h1><p class="sub">Choose the patient type, enter the latest labs, '
            f'and get a guideline-based next step.</p>'
            f'<nav class="seg" aria-label="Patient type">{seg}</nav>')
    if pt not in ("new", "treated"):
        return head
    form = new_form(q) if pt == "new" else treated_form(q)
    result = '<p class="empty">Enter the TSH and select <b>Get recommendation</b>.</p>'
    if "tsh" in q:
        try:
            result = (new_result(q, _load(model_dir / "arm1_cox.json")) if pt == "new"
                      else treated_result(q, _load(model_dir / "arm2_logreg.json")))
        except (TypeError, ValueError):
            result = '<p class="error" role="alert" id="result-title" tabindex="-1">Please enter a valid TSH greater than 0.</p>'
    examples = "".join(f'<a href="/?{urlencode(dict(pt=pt, **ex))}">{esc(name)}</a>' for name, ex in EXAMPLES[pt])
    return f"""{head}
<div class="layout">{form}
<section class="card result" aria-live="polite" aria-label="Recommendation">{result}</section></div>
<div class="examples">Example patients: {examples}</div>"""


def about_page(model_dir: Path) -> str:
    m = _load(model_dir / "arm2_logreg.json")
    perf = (f"<li>On new patients it ranked risk better than the guideline rule alone "
            f"(AUROC {m['test_auroc']:.2f} vs. {m['rule_auroc']:.2f}).</li>") if m else ""
    return f"""<div class="prose"><h1>About {APP_NAME}</h1>
<p>A decision-support tool for adult patients’ thyroid tests. It has two parts:</p>
<ul><li><b>Not on thyroid medication:</b> routes the result using ATA/AACE thresholds. For borderline results
(TSH 4.5–10 with normal Free T4) it shows the 2-year chance of progressing.</li>
<li><b>On levothyroxine:</b> suggests a direction (increase, hold, decrease, or wait), when to recheck, and the
chance that the next TSH will be out of range.</li></ul>
<h2>What it will not do</h2>
<ul><li>Recommend a dose.</li><li>Replace pregnancy-specific care: pregnant patients are referred to ATA 2017 targets.</li>
<li>Account for medications or conditions it is not told about.</li></ul>
<h2>Where the estimates come from</h2>
<ul><li>Trained on MIMIC-III hospital records and checked on later MIMIC-IV patients it had never seen.</li>{perf}
<li>Hospital data overrepresents acutely ill patients; treat estimates as a guide.</li></ul>
<p>Research prototype, Washington University in St. Louis. Not FDA-cleared.</p></div>"""


MANIFEST = {
    "name": APP_NAME, "short_name": "Thyroid", "start_url": "/", "scope": "/", "display": "standalone",
    "background_color": "#f4f5f7", "theme_color": "#1f5fbf",
    "description": "Decision support for thyroid testing and levothyroxine titration.",
    "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any maskable"}],
}

ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><rect width="512" height="512" rx="112" fill="#1f5fbf"/>
<text x="256" y="340" font-family="Arial, Helvetica, sans-serif" font-size="280" font-weight="700" fill="#fff" text-anchor="middle">T</text></svg>"""

# Network-first: always fetch fresh results; fall back to the cached shell when offline.
SERVICE_WORKER = """const C = "thyroid-v1";
self.addEventListener("install", e => e.waitUntil(caches.open(C).then(c => c.addAll(["/", "/about", "/icon.svg"]))));
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request).then(r => r || caches.match("/"))));
});"""


def manifest() -> str:
    return json.dumps(MANIFEST)

