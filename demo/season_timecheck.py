#!/usr/bin/env python3
"""Flag generated lines that mention a season event before it happens (GLM sometimes foreshadows); add
fixes for real ones to season-fixes.json."""
import importlib.util
import re
from pathlib import Path

RULES = [  # (regex, first meeting id where the mention is fine)
    (r"christmas|secret santa|sweater|santa|\bparty\b", "2026-11-24"),
    (r"new (gpus?|cards|hardware)\b.{0,40}\b(in|installed|here|arrived|faster|glorious)|since the install|on the new (gpus?|cards|hardware)|gpus? (are|is) in\b", "2026-11-02"),
    (r"\b600\b|six hundred", "2026-11-13"),
    (r"angstrom bug|ångström bug|2\.7 (nm|nanomet)|peak at 2\.7", "2026-10-27"),
    (r"(paper|it|we) (is|was|got|have|has been) submitted|since (we|the) submi|after (the|we) submi", "2026-11-23"),
    (r"maintenance", "2026-11-26"),
    (r"posterior.{0,60}(flat|barely|broad)|epsilon.{0,40}(flat|barely|unconstrained)", "2026-11-10"),
    (r"all (the )?(48|forty-eight)\b.{0,30}(done|finished|complete)", "2026-10-23"),
    (r"storage outage|outage", "2026-09-24"),
    (r"\b(gpus?|cards)\b.{0,40}\bordered\b|order (was|is|has been) placed", "2026-10-19"),
    (r"\bingrid\b", "2026-11-25"), (r"\byusuf\b", "2026-12-03"), (r"\bhenrik\b", "2026-10-26"), (r"\bmateo\b", "2026-09-23"),
    (r"\bmarta\b", "2026-10-08"), (r"\bpetra\b.{0,60}(sent|data arrived|new data)", "2026-09-17"),
]
spec = importlib.util.spec_from_file_location("season", Path(__file__).with_name("season.py"))
season = importlib.util.module_from_spec(spec)
spec.loader.exec_module(season)
for r in season.season_records(quiet=True):   # generated meetings with season-fixes.json applied
    if r.get("original"):
        continue
    for i, x in enumerate(r["lines"]):
        for pat, first in RULES:
            if r["id"] < first and re.search(pat, x["text"], re.I):
                print(f"{r['id']} #{i} [{pat[:25]}] {x['speaker']}: {x['text']}")
