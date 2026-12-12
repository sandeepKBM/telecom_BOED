"""[telecom_boed] S6: the data source of an SFT / DAgger row, from its run's config name (or an explicit --source).

Tags: teacher (S1 boed-script), attempts (S6 A), persona (S6 B), mms (S6 C), star (S6 E, the student's own successes), oracle (S6 F1,
oracle-teacher-shadow), dagger_teacher (S4 / build_dagger with the script teacher), dagger_oracle (S6 F2, oracle labels).
Rows keep the tag so later SFT mixtures can include or drop each source (learn/mix_data.py).
"""
from __future__ import annotations

from typing import Optional

SOURCES = ("teacher", "attempts", "persona", "mms", "star", "oracle", "dagger_teacher", "dagger_oracle")
_PREFIX = (("s6a_", "attempts"), ("s6b_", "persona"), ("s6c_", "mms"), ("s6e_", "star"), ("s6f1_", "oracle"), ("s6f2_", "dagger_oracle"),
           ("s4_dagger", "dagger_teacher"), ("s1_teacher", "teacher"), ("s6_teacher", "teacher"))


def source_for_run(run_name: str, explicit: Optional[str] = None) -> str:
    """explicit (validated) if given, else the tag of the first matching config-name prefix, else 'unknown'."""
    if explicit is not None:
        if explicit not in SOURCES:
            raise ValueError(f"unknown source {explicit!r}; valid: {SOURCES}")
        return explicit
    for p, tag in _PREFIX:
        if run_name.startswith(p):
            return tag
    return "unknown"
