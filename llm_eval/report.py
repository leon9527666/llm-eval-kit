"""JSON and HTML report writers."""

from __future__ import annotations

import html
import json
from pathlib import Path

from .models import EvalReport


def write_json(report: EvalReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return p


def write_html(report: EvalReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    summary = report.to_dict()["summary"]
    avg = summary["metric_averages"]

    metric_cells = "".join(
        f"<th>{html.escape(name)}<br><small>avg {value:.3f}</small></th>"
        for name, value in avg.items()
    )

    rows = []
    for r in report.results:
        score_cells = "".join(
            f"<td class='{'ok' if s.passed else 'bad'}'>{s.score:.3f}"
            f"<br><small>{html.escape(s.reason)}</small></td>"
            for s in r.scores
        )
        status = "PASS" if r.passed else "FAIL"
        rows.append(
            "<tr>"
            f"<td>{html.escape(r.case.id)}</td>"
            f"<td>{html.escape(r.case.question)}</td>"
            f"<td>{html.escape(r.prediction.answer[:160])}</td>"
            f"<td>{r.prediction.latency_ms:.1f} ms</td>"
            f"<td class='{'ok' if r.passed else 'bad'}'>{status}</td>"
            f"{score_cells}"
            "</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>LLM eval report</title>
<style>
body{{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;color:#1f2937}}
h1{{font-size:22px}} .cards{{display:flex;gap:16px;margin:20px 0}}
.card{{border:1px solid #e5e7eb;border-radius:10px;padding:16px 20px;min-width:140px}}
.card b{{font-size:26px;display:block;margin-top:6px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border:1px solid #e5e7eb;padding:8px;text-align:left;vertical-align:top}}
th{{background:#f9fafb}} .ok{{color:#15803d}} .bad{{color:#b91c1c}}
small{{color:#6b7280}}
</style></head><body>
<h1>LLM eval report</h1>
<div class="cards">
<div class="card">Total<b>{summary['total']}</b></div>
<div class="card">Passed<b>{summary['passed']}</b></div>
<div class="card">Pass rate<b>{summary['pass_rate']:.1%}</b></div>
<div class="card">Avg latency<b>{summary['avg_latency_ms']:.1f} ms</b></div>
</div>
<table><thead><tr><th>ID</th><th>Question</th><th>Answer</th><th>Latency</th><th>Status</th>{metric_cells}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>
</body></html>"""
    p.write_text(doc, encoding="utf-8")
    return p


def print_summary(report: EvalReport) -> None:
    s = report.to_dict()["summary"]
    print(f"Total     : {s['total']}")
    print(f"Passed    : {s['passed']}")
    print(f"Pass rate : {s['pass_rate']:.1%}")
    print(f"Avg latency: {s['avg_latency_ms']:.1f} ms")
    for name, value in s["metric_averages"].items():
        print(f"  {name:<20} {value:.4f}")
