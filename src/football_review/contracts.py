"""Typed records for cases, packets, reviews and annotations, plus validation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable

FAMILIES = {"A": "information leakage", "B": "label construction"}
DEFECT_TYPES = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
VERSIONS = ("defective", "repaired")
ROLES = ("final", "development")


@dataclass
class CaseSpec:
    case_id: str
    defect_type: str
    sample: str
    role: str
    # Shown to the reviewer (identical across versions):
    title: str
    purpose: str
    prediction_time: str
    target: str
    evaluation_claim: str
    data_files: dict[str, str]
    template: str
    slots: dict[str, dict[str, str]]
    doc_excerpt: str = ""
    # Private (never shown to the reviewer):
    expected_finding: str = ""
    mechanism: str = ""
    location: str = ""
    non_target_limitations: list[str] = field(default_factory=list)
    provenance: str = ""
    arrange: Callable | None = None  # builds case-specific data files in the run dir
    verify: Callable | None = None   # (run_dirs) -> dict of checks

    @property
    def family(self) -> str:
        return DEFECT_TYPES[self.defect_type]

    def render_code(self, version: str) -> str:
        code = self.template
        for key, value in self.slots[version].items():
            code = code.replace("{{" + key + "}}", value)
        if "{{" in code:
            raise ValueError(f"{self.case_id}/{version}: unfilled slot in template")
        return code


def validate_spec(spec: CaseSpec) -> list[str]:
    errors = []
    if spec.defect_type not in DEFECT_TYPES:
        errors.append(f"unknown defect type {spec.defect_type}")
    if spec.role not in ROLES:
        errors.append(f"unknown role {spec.role}")
    if set(spec.slots) != set(VERSIONS):
        errors.append("slots must define exactly the defective and repaired versions")
    elif set(spec.slots["defective"]) != set(spec.slots["repaired"]):
        errors.append("versions must fill the same slots")
    for v in VERSIONS:
        try:
            spec.render_code(v)
        except (ValueError, KeyError) as e:
            errors.append(str(e))
    if spec.role == "final" and not (spec.expected_finding and spec.mechanism and spec.verify):
        errors.append("final cases need expected_finding, mechanism and verify")
    if not spec.provenance:
        errors.append("missing provenance")
    return errors


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_study(specs: list[CaseSpec]) -> list[str]:
    errors = []
    ids = [s.case_id for s in specs]
    if len(ids) != len(set(ids)):
        errors.append("duplicate case ids")
    for s in specs:
        errors += [f"{s.case_id}: {e}" for e in validate_spec(s)]
    final_samples = {s.sample for s in specs if s.role == "final"}
    dev_samples = {s.sample for s in specs if s.role == "development"}
    if final_samples & dev_samples:
        errors.append(f"final/development sample overlap: {final_samples & dev_samples}")
    final = [s for s in specs if s.role == "final"]
    for t in DEFECT_TYPES:
        n = sum(s.defect_type == t for s in final)
        if final and n != 2:
            errors.append(f"type {t}: expected 2 final cases, found {n}")
    return errors
