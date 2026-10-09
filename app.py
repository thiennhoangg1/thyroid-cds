"""Thyroid CDS prototype web app. Standard library only.

    python3 app.py            ->  http://localhost:8000
"""

from __future__ import annotations

import html
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import arms

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Thyroid CDS prototype</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
  form {{ border: 1px solid #ddd; border-radius: 8px; padding: 1rem 1.25rem; margin-bottom: 1.5rem; }}
  label {{ display: block; margin: .5rem 0; }}
  input[type=number] {{ width: 8rem; }}
  .result {{ background: #f3f7ff; border-left: 4px solid #3b6fd8; padding: .75rem 1rem; margin-top: 1rem; }}
  .note {{ color: #777; font-size: .85rem; }}
</style></head><body>
<h1>Thyroid CDS prototype</h1>
<p class="note">Decision support only. Never outputs a dose. Not for clinical use.</p>

<form method="get" action="/">
  <h2>Arm 1: new / undiagnosed patient</h2>
  <input type="hidden" name="arm" value="1">
  <label>TSH (uIU/mL) <input type="number" step="any" name="tsh" required value="{a1_tsh}"></label>
  <label>Free T4 (ng/dL, blank if not drawn) <input type="number" step="any" name="ft4" value="{a1_ft4}"></label>
  <label><input type="checkbox" name="pregnant" {a1_preg}> Pregnant</label>
  <label><input type="checkbox" name="symptomatic" {a1_sym}> Hyperthyroid symptoms</label>
  <label><input type="checkbox" name="tpo" {a1_tpo}> TPO antibody positive</label>
  <button>Evaluate</button>
  {a1_result}
</form>

<form method="get" action="/">
  <h2>Arm 2: on levothyroxine</h2>
  <input type="hidden" name="arm" value="2">
  <label>TSH (uIU/mL) <input type="number" step="any" name="tsh" required value="{a2_tsh}"></label>
  <label>Weeks since last dose change (blank if unknown) <input type="number" step="any" name="weeks" value="{a2_weeks}"></label>
  <label><input type="checkbox" name="pregnant" {a2_preg}> Pregnant</label>
  <button>Evaluate</button>
  {a2_result}
</form>
</body></html>"""


def _num(q: dict, key: str) -> float | None:
    v = q.get(key, [""])[0].strip()
    return float(v) if v else None


def render(query: str) -> str:
    q = parse_qs(query)
    arm = q.get("arm", [""])[0]
    fields = {k: "" for k in ["a1_tsh", "a1_ft4", "a1_preg", "a1_sym", "a1_tpo", "a1_result",
                              "a2_tsh", "a2_weeks", "a2_preg", "a2_result"]}
    checked = lambda k: "checked" if k in q else ""
    try:
        if arm == "1":
            tsh, ft4 = _num(q, "tsh"), _num(q, "ft4")
            r = arms.arm1(tsh, ft4, "pregnant" in q, "symptomatic" in q, "tpo" in q)
            risk = (f"<br><b>Estimated 2-year progression risk: {r['risk_2y']:.1%}</b> "
                    "<span class='note'>(placeholder from published base rates)</span>") if r["risk_2y"] else ""
            fields.update(a1_tsh=tsh, a1_ft4="" if ft4 is None else ft4, a1_preg=checked("pregnant"),
                          a1_sym=checked("symptomatic"), a1_tpo=checked("tpo"),
                          a1_result=f"<div class='result'><b>{r['route']}</b><br>{html.escape(r['message'])}{risk}</div>")
        elif arm == "2":
            tsh, weeks = _num(q, "tsh"), _num(q, "weeks")
            r = arms.arm2(tsh, weeks, "pregnant" in q)
            fields.update(a2_tsh=tsh, a2_weeks="" if weeks is None else weeks, a2_preg=checked("pregnant"),
                          a2_result=f"<div class='result'><b>{r['direction']}</b> · retest in ~{r['retest_weeks']} weeks"
                                    f"<br>{html.escape(r['message'])}</div>")
    except (TypeError, ValueError):
        fields[f"a{arm}_result"] = "<div class='result'>Please enter a valid TSH.</div>"
    return PAGE.format(**fields)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/":
            self.send_error(404)
            return
        body = render(url.query).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Thyroid CDS prototype running at http://localhost:{port}")
    HTTPServer(("", port), Handler).serve_forever()
