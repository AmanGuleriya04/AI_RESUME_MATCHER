import re
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd


# --------------- CONFIG ---------------

# Use dataset copied into this project folder
JOBS_CSV_PATH = str(
    Path(__file__).with_name("jobs_dataset_800_plus.csv")
)

SKILL_KEYWORDS = [
    "python",
    "java",
    "c++",
    "html",
    "css",
    "javascript",
    "react",
    "django",
    "flask",
    "rest api",
    "sql",
    "mysql",
    "postgresql",
    "excel",
    "power bi",
    "tableau",
    "matplotlib",
    "pandas",
    "statistics",
    "machine learning",
    "git",
    "github",
    "communication",
    "recruitment",
    "ms office",
    "hr policies",
    "troubleshooting",
    "windows",
    "networking",
    "customer service",
]

STOPWORDS = {
    "the",
    "and",
    "is",
    "in",
    "on",
    "at",
    "for",
    "to",
    "of",
    "a",
    "an",
    "with",
    "as",
    "by",
    "from",
    "that",
    "this",
    "it",
    "be",
}


# --------------- NLP HELPERS ---------------


def clean_text(text: str) -> str:
    """Lowercase, remove punctuation and extra spaces."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS]


def extract_skills(resume_text: str, skill_vocab: List[str] | None = None) -> List[str]:
    """
    Very simple skill extraction:
    - clean + tokenize
    - match against SKILL_KEYWORDS (allow partial matches)
    """
    text_clean = clean_text(resume_text)
    tokens = tokenize(text_clean)
    text_joined = " " + " ".join(tokens) + " "

    # if no custom vocabulary is provided, fall back to SKILL_KEYWORDS
    skills_source = skill_vocab if skill_vocab is not None else SKILL_KEYWORDS

    found_skills = set()
    for skill in skills_source:
        skill_clean = clean_text(skill)
        if " " in skill_clean:
            words = skill_clean.split()
            if all(w in text_joined for w in words):
                found_skills.add(skill_clean)
        else:
            if f" {skill_clean} " in text_joined:
                found_skills.add(skill_clean)

    return sorted(found_skills)


# --------------- JOB MATCHING ---------------


def load_jobs(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # we assume the dataset has a column named 'required_skills'
    df["required_skills_list"] = df["required_skills"].apply(
        lambda s: [clean_text(x).strip() for x in str(s).split(",")]
    )
    return df


def compute_skill_match(
    candidate_skills: List[str], required_skills: List[str]
) -> Tuple[float, List[str], List[str]]:
    candidate_set = set(candidate_skills)
    required_set = set(required_skills)

    matched = sorted(candidate_set & required_set)
    missing = sorted(required_set - candidate_set)

    if not required_set:
        return 0.0, matched, missing

    match_pct = (len(matched) / len(required_set)) * 100.0
    return match_pct, matched, missing


def eligibility_status(match_pct: float) -> str:
    if match_pct >= 70:
        return "Eligible"
    if 40 <= match_pct < 70:
        return "Partially Eligible"
    return "Not Eligible"


def recommend_jobs(resume_text: str, jobs_csv: str) -> List[Dict]:
    df = load_jobs(jobs_csv)

    # Clean resume once and use it directly to check which required
    # skills are present. This makes matching very robust.
    text_clean = clean_text(resume_text)
    tokens = tokenize(text_clean)
    text_joined = " " + " ".join(tokens) + " "

    # We also keep a simple list of unique words from the resume as
    # "candidate skills" for display purposes.
    candidate_skills = sorted(set(tokens))

    results: List[Dict] = []
    has_exp = "experience_level" in df.columns
    has_job_type = "job_type" in df.columns

    for _, row in df.iterrows():
        required_skills = row["required_skills_list"]

        # A required skill is considered matched if all of its words
        # appear somewhere in the cleaned resume text.
        matched = []
        missing = []
        for skill in required_skills:
            words = skill.split()
            if all(w in text_joined for w in words):
                matched.append(skill)
            else:
                missing.append(skill)

        if required_skills:
            match_pct = (len(matched) / len(required_skills)) * 100.0
        else:
            match_pct = 0.0
        status = eligibility_status(match_pct)

        experience_level = row["experience_level"] if has_exp else "Not specified"
        job_type = row["job_type"] if has_job_type else "Not specified"

        result = {
            "job_id": row.get("job_id", ""),
            "job_title": row.get("job_title", "Unknown Role"),
            "candidate_skills": candidate_skills,
            "required_skills": required_skills,
            "matched_skills": matched,
            "missing_skills": missing,
            "match_percentage": round(match_pct, 2),
            "experience_level": experience_level,
            "job_type": job_type,
            "eligibility": status,
        }
        results.append(result)

    results.sort(key=lambda r: r["match_percentage"], reverse=True)
    return results


# --------------- CLI DEMO ---------------


def main() -> None:
    print("=== AI-Based Resume Skill Matching & Job Recommendation ===")
    print("Paste a short resume summary (or type and press Enter twice):")

    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line.strip():
            break
        lines.append(line)
    resume_text = "\n".join(lines)

    if not resume_text.strip():
        print("No resume text provided. Exiting.")
        return

    results = recommend_jobs(resume_text, JOBS_CSV_PATH)

    if not results:
        print("No jobs loaded from dataset.")
        return

    print("\nExtracted candidate skills:")
    print(", ".join(results[0]["candidate_skills"]) or "None found")

    # Best matching job (first after sorting)
    best = results[0]
    print(
        f"\nOverall best match: {best['job_title']} "
        f"with {best['match_percentage']}% skill match "
        f"({best['eligibility']})."
    )

    print("\nJob recommendations (detailed):")
    for r in results:
        print(f"\n--- {r['job_title']} ({r['experience_level']}, {r['job_type']}) ---")
        print(f"Skill match: {r['match_percentage']}%")
        print(f"Eligibility: {r['eligibility']}")
        print(f"Matched skills: {', '.join(r['matched_skills']) or 'None'}")
        print(f"Missing skills: {', '.join(r['missing_skills']) or 'None'}")
        print(
            f"You match {r['match_percentage']}% of the required skills for {r['job_title']}. "
            f"You are {r['eligibility'].lower()} for this role."
        )


if __name__ == "__main__":
    main()

