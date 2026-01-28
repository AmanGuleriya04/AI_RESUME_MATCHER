# AI-Based Resume Skill Matching & Job Recommendation System

This project is a **simple, explainable AI system** that helps recruiters match
candidate resumes against a set of predefined job roles.

It uses **basic NLP + rule-based logic** (no black-box machine learning) to:

- Clean resume text.
- Extract candidate skills using keyword matching.
- Compare extracted skills with recruiter-defined job requirements from `jobs.csv`.
- Compute a **skill match percentage** for each job.
- Classify the candidate as **Eligible / Partially Eligible / Not Eligible** for every role.

## Project Structure

- `resume_matcher/main.py` – main Python script with NLP, skill matching, and CLI demo.
- `resume_matcher/jobs.csv` – manual recruiter-side job dataset.
- `resume_matcher/__init__.py` – marks the folder as a Python package.

## How to Run

1. Install dependencies (only once):

```bash
pip install pandas
```

2. From the `AI PROJECT` folder, run:

```bash
cd "D:\AI PROJECT"
python -m resume_matcher.main
```

3. Paste a short resume summary when prompted, then press **Enter on a blank line**.

The program will print:

- Extracted candidate skills.
- Recommended job roles with match percentages.
- Matched and missing skills.
- A friendly sentence like:

> You match 75% of the required skills for Data Analyst. You are eligible for this role.

