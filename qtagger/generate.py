"""Seeded synthetic question-bank generator with ground-truth tags.

Produces:
  data/standards.json  - the authored framework (40 objectives)
  data/questions.csv   - 400+ synthetic questions with true objective, Bloom
                         level, difficulty, plus a messy `legacy_tag` column that
                         mimics the client's inconsistent metadata.

Everything is deterministic for a given seed.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from .framework_spec import OBJECTIVES, STANDARD_FIELDS

BLOOM_LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
DIFFICULTY_LEVELS = ["easy", "medium", "hard"]

# Bloom stem frames. Placeholders: {term} {term2} {fact} {concept} {claim} {task}
FRAMES: dict[str, list[str]] = {
    "Remember": [
        "Define the term '{term}'.",
        "What is meant by {term}?",
        "State the rule that says {fact}. Fill in the missing word: {blank}.",
        "List two key words used when studying {concept}.",
        "Recall the definition of {term} and write it down.",
        "Which term describes the following: {fact}?",
        "Name the vocabulary word: {term} or {term2}? Identify which one matches '{fact}'.",
        "Identify the {term} in this problem: {task}",
        "What is the {term}? Choose the correct description.",
    ],
    "Understand": [
        "Explain in your own words why {fact}.",
        "Describe what {term} means when working with {concept}.",
        "Summarize how {concept} works in two or three sentences.",
        "Give an example that illustrates {term}.",
        "Interpret this statement for a younger student: '{fact}'.",
        "Paraphrase the idea that {fact}.",
        "Why is it true that {fact}? Explain.",
        "Which statement best describes {term}? Explain your choice.",
        "What happens to {term} in this situation, and why? {task}",
    ],
    "Apply": [
        "{task}",
        "{task}",
        "{task} Show your work.",
        "Use what you know about {concept} to solve: {task}",
        "Explain how you would solve this, then solve it: {task}",
        "Describe the steps and find the answer: {task}",
    ],
    "Analyze": [
        "Compare {term} and {term2}. How are they alike and how are they different?",
        "A student answered this problem: \"{task}\" The student's work skipped a step. Examine the work and identify where the reasoning breaks down.",
        "Differentiate between {term} and {term2} using an example of each.",
        "Analyze the relationship between {term} and {term2} in {concept}.",
        "Organize the following ideas into a diagram that shows how they connect: {term}, {term2}, {concept}.",
        "What pattern do you notice when you examine several examples of {term}? Break the problem into parts: {task}",
        "Explain why the answer to \"{task}\" would change if one of the numbers were doubled.",
        "Which information in this problem is not needed? {task}",
    ],
    "Evaluate": [
        "A classmate claims that {claim}. Do you agree or disagree? Justify your answer.",
        "Critique this reasoning: \"{claim}.\" Is it correct? Defend your decision with evidence about {concept}.",
        "Two students solved \"{task}\" using different methods. Judge which method is more efficient and justify your choice.",
        "Assess the statement: '{claim}'. Support your evaluation with an example.",
        "Decide whether this conclusion is valid and argue your position: {claim}.",
        "Is it reasonable to say that {claim}? Explain your thinking.",
    ],
    "Create": [
        "Design your own word problem that requires {concept}, then write a complete solution.",
        "Create a poster or model that teaches a younger student about {term} and {term2}.",
        "Write an original problem similar to \"{task}\" but with a new context, and construct an answer key.",
        "Plan an investigation to test the idea that {fact}. Describe the steps and materials you would use.",
        "Compose a short explanation, with a diagram you invent, that connects {term} to {concept}.",
        "Develop a method to check answers for problems about {concept} and produce one worked example.",
        "Suppose you had to teach {term} with only everyday objects. Describe the activity you would make up.",
    ],
}

# Base steps (cognitive steps) per Bloom level used for ground-truth difficulty.
BLOOM_BASE_STEPS = {"Remember": 1, "Understand": 1, "Apply": 0, "Analyze": 2, "Evaluate": 3, "Create": 4}

# Expected share of items per Bloom level in a "typical" bank (Apply-heavy, Create-light)
BLOOM_WEIGHTS = {"Remember": 0.17, "Understand": 0.20, "Apply": 0.33, "Analyze": 0.13, "Evaluate": 0.10, "Create": 0.07}

CONTEXTS = [
    "During a school fair, ", "For homework, ", "In the lab notebook, ", "On the class field trip, ",
    "", "", "", "", "", "",
]


def standards_records() -> list[dict]:
    return [{k: o[k] for k in STANDARD_FIELDS} for o in OBJECTIVES]


def _fill(frame: str, obj: dict, rng: random.Random) -> tuple[str, int]:
    terms = obj["terms"]
    t1, t2 = rng.sample(terms, 2)
    fact = rng.choice(obj["facts"])
    claim = rng.choice(obj["claims"])
    task, steps = rng.choice(obj["apply"])(rng)
    words = fact.split()
    idx = max(range(len(words)), key=lambda i: len(words[i]))
    blank = " ".join(w if i != idx else "____" for i, w in enumerate(words))
    concept = obj["title"].lower()
    text = frame.format(term=t1, term2=t2, fact=fact, claim=claim, task=task,
                        concept=concept, blank=blank)
    uses_task = "{task}" in frame
    return text, (steps if uses_task else 0)


def _difficulty(bloom: str, task_steps: int, grade: int, n_words: int, rng: random.Random) -> tuple[float, int]:
    steps = BLOOM_BASE_STEPS[bloom] + task_steps
    score = 0.55 * BLOOM_LEVELS.index(bloom) + 0.6 * steps + 0.25 * (grade - 6) + 0.02 * n_words + rng.gauss(0, 0.45)
    return score, steps


def _legacy_tag(code: str, obj: dict, rng: random.Random) -> str:
    """Mimic inconsistent client metadata."""
    u = rng.random()
    if u < 0.35:
        return ""
    if u < 0.50:
        return code.split(".", 1)[1]                     # e.g. 'RP.2' (grade lost)
    if u < 0.62:
        return f"Gr{obj['grade']} {obj['title'].split()[0].lower()}"  # free text
    if u < 0.70:
        other = rng.choice(OBJECTIVES)["code"]           # simply wrong
        return other
    return code.lower() if rng.random() < 0.3 else code


def generate_questions(seed: int = 2026, n_target: int = 720, gap_fraction: float = 0.12,
                       bloom_label_noise: float = 0.05) -> pd.DataFrame:
    """Generate the synthetic bank.

    For each objective we draw per-Bloom counts from BLOOM_WEIGHTS and then
    zero out a random `gap_fraction` of (objective, Bloom) cells so the coverage
    report has real gaps to find.

    `bloom_label_noise` moves that share of Bloom labels to an ADJACENT level to
    mimic annotator disagreement (real reviewers often disagree by one level).
    Affected rows are flagged in the `label_noise` column.
    """
    rng = random.Random(seed)
    per_obj = n_target / len(OBJECTIVES)
    rows = []
    qid = 1
    for obj in OBJECTIVES:
        for bloom in BLOOM_LEVELS:
            lam = per_obj * BLOOM_WEIGHTS[bloom]
            count = max(0, int(round(rng.gauss(lam, max(1.0, lam * 0.35)))))
            if rng.random() < gap_fraction:
                count = rng.choice([0, 1])
            seen: set[str] = set()
            tries = made = 0
            while made < count and tries < 80:
                tries += 1
                frame = rng.choice(FRAMES[bloom])
                text, task_steps = _fill(frame, obj, rng)
                if bloom == "Apply" and rng.random() < 0.3:
                    text = rng.choice(CONTEXTS) + text[0].lower() + text[1:] if rng.random() < 0.5 else text
                if text in seen:
                    continue
                seen.add(text)
                made += 1
                label, noisy = bloom, False
                if rng.random() < bloom_label_noise:
                    bi = BLOOM_LEVELS.index(bloom)
                    label = BLOOM_LEVELS[min(5, max(0, bi + rng.choice([-1, 1])))]
                    noisy = label != bloom
                score, steps = _difficulty(bloom, task_steps, obj["grade"], len(text.split()), rng)
                rows.append(dict(
                    question_id=f"Q{qid:04d}", text=text, subject=obj["subject"], grade=obj["grade"],
                    objective=obj["code"], bloom=label, steps=steps, difficulty_score=round(score, 3),
                    legacy_tag=_legacy_tag(obj["code"], obj, rng), label_noise=noisy,
                ))
                qid += 1
    df = pd.DataFrame(rows)
    q1, q2 = df["difficulty_score"].quantile([1 / 3, 2 / 3])
    df["difficulty"] = pd.cut(df["difficulty_score"], [-1e9, q1, q2, 1e9], labels=DIFFICULTY_LEVELS).astype(str)
    return df


def write_data(data_dir: str | Path, seed: int = 2026, n_target: int = 720) -> tuple[Path, Path]:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    std_path = data_dir / "standards.json"
    q_path = data_dir / "questions.csv"
    std_path.write_text(json.dumps({
        "framework": "Quillmark Learning Press - House Learning Objectives (fictional demo)",
        "version": "1.0",
        "note": "Original generic objectives written for this portfolio demo; not copied from any official standard.",
        "objectives": standards_records(),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    generate_questions(seed=seed, n_target=n_target).to_csv(q_path, index=False)
    return std_path, q_path
