"""CSV and Excel export of tags, review queue and coverage."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Font, PatternFill

from .standards import Framework

SHEETS = ("Tags", "ReviewQueue", "CoverageMatrix", "CoverageGaps", "Standards")


def export_csv(tagged: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tagged.to_csv(path, index=False)
    return path


def standards_frame(framework: Framework) -> pd.DataFrame:
    return pd.DataFrame([{"code": o.code, "grade": o.grade, "subject": o.subject, "domain": o.domain,
                          "title": o.title, "description": o.description, "keywords": ", ".join(o.keywords)}
                         for o in framework.objectives])


def export_excel(path: str | Path, tagged: pd.DataFrame, queue: pd.DataFrame, matrix: pd.DataFrame,
                 gaps: pd.DataFrame, framework: Framework) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = {"Tags": tagged, "ReviewQueue": queue, "CoverageMatrix": matrix.reset_index().rename(columns={"index": "objective"}),
              "CoverageGaps": gaps, "Standards": standards_frame(framework)}
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, frame in frames.items():
            frame.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor="DCE6F1")
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(60, max(8, width + 2))
            ws.freeze_panes = "A2"
    return path
