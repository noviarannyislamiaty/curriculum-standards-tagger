"""Command-line interface.

  python3 -m qtagger.cli generate            # (re)create data/standards.json + data/questions.csv
  python3 -m qtagger.cli train               # fit on the full bank -> models/tagger.pkl
  python3 -m qtagger.cli evaluate            # held-out metrics + confusion matrix PNGs
  python3 -m qtagger.cli tag "Find the slope of the line through (1, 2) and (3, 8)."
  python3 -m qtagger.cli tag-file data/questions.csv --out outputs/tagged.csv --xlsx outputs/tagged.xlsx
  python3 -m qtagger.cli coverage            # coverage heatmap + gap table
  python3 -m qtagger.cli demo                # all of the above into outputs/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .coverage import coverage_gaps, coverage_matrix, coverage_summary, plot_coverage_heatmap
from .evaluate import run_evaluation
from .export import export_csv, export_excel
from .generate import write_data
from .paths import DATA_DIR, MODEL_PATH, OUTPUT_DIR, QUESTIONS_PATH, STANDARDS_PATH
from .pipeline import QuestionTagger, queue_summary, review_queue
from .standards import Framework


def _load_tagger(model: Path, standards: Path, questions: Path) -> QuestionTagger:
    if model.exists():
        return QuestionTagger.load(model)
    return QuestionTagger(Framework.load(standards)).fit(pd.read_csv(questions))


def cmd_generate(a) -> int:
    s, q = write_data(a.data_dir, seed=a.seed, n_target=a.n)
    print(f"wrote {s} and {q} ({len(pd.read_csv(q))} questions)")
    return 0


def cmd_train(a) -> int:
    fw = Framework.load(a.standards)
    t = QuestionTagger(fw).fit(pd.read_csv(a.questions))
    print(f"saved model to {t.save(a.model)}")
    return 0


def cmd_evaluate(a) -> int:
    res = run_evaluation(pd.read_csv(a.questions), Framework.load(a.standards), a.out, seed=a.seed)
    print(json.dumps(res, indent=2))
    return 0


def cmd_tag(a) -> int:
    t = _load_tagger(Path(a.model), Path(a.standards), Path(a.questions))
    print(json.dumps(t.tag([a.text], k=a.k)[0].to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_tag_file(a) -> int:
    t = _load_tagger(Path(a.model), Path(a.standards), Path(a.questions))
    df = pd.read_csv(a.input)
    if "text" not in df.columns:
        print("input CSV needs a 'text' column", file=sys.stderr)
        return 2
    tagged = t.tag_frame(df, k=a.k)
    export_csv(tagged, a.out)
    if a.xlsx:
        m = coverage_matrix(tagged, t.framework, "pred_objective", "pred_bloom")
        export_excel(a.xlsx, tagged, review_queue(tagged), m, coverage_gaps(m, a.min_items), t.framework)
    print(json.dumps(queue_summary(tagged), indent=2))
    return 0


def cmd_coverage(a) -> int:
    fw = Framework.load(a.standards)
    df = pd.read_csv(a.questions)
    m = coverage_matrix(df, fw)
    out = Path(a.out)
    plot_coverage_heatmap(m, out / "coverage_heatmap.png", a.min_items)
    coverage_gaps(m, a.min_items).to_csv(out / "coverage_gaps.csv", index=False)
    print(json.dumps(coverage_summary(m, a.min_items), indent=2))
    return 0


def cmd_demo(a) -> int:
    out = Path(a.out)
    fw = Framework.load(a.standards)
    df = pd.read_csv(a.questions)
    res = run_evaluation(df, fw, out, seed=a.seed)
    tagger = QuestionTagger(fw).fit(df)
    tagger.save(a.model)
    m = coverage_matrix(df, fw)
    plot_coverage_heatmap(m, out / "coverage_heatmap.png", a.min_items)
    gaps = coverage_gaps(m, a.min_items)
    gaps.to_csv(out / "coverage_gaps.csv", index=False)
    # Tag a few unseen, hand-written questions (not in the bank) to show the review queue
    new = pd.DataFrame({"question_id": [f"NEW{i}" for i in range(1, 7)], "text": [
        "A smoothie recipe uses 3 cups of yogurt for every 2 cups of fruit. How much fruit goes with 9 cups of yogurt?",
        "Why does a metal spoon feel colder than a wooden spoon at the same temperature?",
        "Invent a board game that teaches players how to add negative numbers, and write its rules.",
        "A student says the slope between (2, 3) and (6, 11) is 1/2. Is the student right? Justify.",
        "Name the organelle where cellular respiration happens.",
        "Estimate how many litres of water a leaky tap wastes in a week if it drips 2 mL every second.",
    ]})
    tagged_new = tagger.tag_frame(new)
    tagged_new.to_csv(out / "demo_new_questions_tagged.csv", index=False)
    test_pred = pd.read_csv(out / "test_predictions.csv")
    export_excel(out / "quillmark_tagging_report.xlsx", test_pred, review_queue(test_pred), m, gaps, fw)
    summary = {"metrics": res, "coverage": coverage_summary(m, a.min_items),
               "test_review_queue": queue_summary(test_pred)}
    (out / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qtagger", description="Exam question tagger: objectives, Bloom, difficulty")
    p.add_argument("--standards", default=str(STANDARDS_PATH))
    p.add_argument("--questions", default=str(QUESTIONS_PATH))
    p.add_argument("--model", default=str(MODEL_PATH))
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--data-dir", default=str(DATA_DIR))
    g.add_argument("--seed", type=int, default=2026); g.add_argument("--n", type=int, default=720)
    g.set_defaults(fn=cmd_generate)
    sub.add_parser("train").set_defaults(fn=cmd_train)
    e = sub.add_parser("evaluate"); e.add_argument("--out", default=str(OUTPUT_DIR)); e.add_argument("--seed", type=int, default=7)
    e.set_defaults(fn=cmd_evaluate)
    t = sub.add_parser("tag"); t.add_argument("text"); t.add_argument("-k", type=int, default=3); t.set_defaults(fn=cmd_tag)
    f = sub.add_parser("tag-file"); f.add_argument("input"); f.add_argument("--out", required=True)
    f.add_argument("--xlsx"); f.add_argument("-k", type=int, default=3); f.add_argument("--min-items", type=int, default=2)
    f.set_defaults(fn=cmd_tag_file)
    c = sub.add_parser("coverage"); c.add_argument("--out", default=str(OUTPUT_DIR)); c.add_argument("--min-items", type=int, default=2)
    c.set_defaults(fn=cmd_coverage)
    d = sub.add_parser("demo"); d.add_argument("--out", default=str(OUTPUT_DIR)); d.add_argument("--seed", type=int, default=7)
    d.add_argument("--min-items", type=int, default=2); d.set_defaults(fn=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
