#!/usr/bin/env python3
"""Fail if any tracked file contains participant-level data.

Checks every file under version control (outputs/ included):
- T1DiabetesGranada participant identifiers (LIB followed by digits);
- CSV files whose header has a participant identifier column.
Participant-level outputs belong in outputs/private/ (git-ignored).
"""
import csv
import re
import subprocess
import sys
from pathlib import Path

ID_PATTERN = re.compile(r"\bLIB\d{5,}\b")
ID_COLUMNS = {"subject_id", "patient_id", "participant_id", "real_patient_id"}
TEXT = {".csv", ".tsv", ".json", ".txt", ".md", ".yaml", ".yml", ".py", ".tex", ".cff", ".toml"}

files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
findings = []
for name in files:
    path = Path(name)
    if path.suffix.lower() not in TEXT or not path.is_file():
        continue
    text = path.read_text(encoding="utf-8", errors="ignore")
    if ID_PATTERN.search(text):
        findings.append(f"{name}: participant identifier")
    if path.suffix.lower() in {".csv", ".tsv"} and text:
        header = next(csv.reader([text.splitlines()[0]]), [])
        if ID_COLUMNS & {h.strip().lower() for h in header}:
            findings.append(f"{name}: participant identifier column")
if findings:
    sys.exit("Participant-level data found in tracked files:\n" + "\n".join(findings))
print(f"Privacy scan passed ({len(files)} tracked files).")
