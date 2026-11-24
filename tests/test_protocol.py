"""Protocol-isolation tests: private truth never reaches a provider; outputs are preserved."""

import json

import pytest

from football_review import runner
from football_review.cases import ALL_SPECS
from football_review.contracts import CaseSpec, validate_spec, validate_study

MANIFEST = runner.MANIFEST
PRIVATE_KEYS = ["case_id", "version", "defect_type", "expected_finding", "mechanism", "location"]
FORBIDDEN_WORDS = ["defective", "repaired", "planted", "leakage", "answer key"]


def _manifest():
    if not MANIFEST.exists():
        pytest.skip("cases not built")
    return json.loads(MANIFEST.read_text())


def test_study_is_valid():
    assert validate_study(ALL_SPECS) == []


def test_validation_rejects_bad_specs():
    bad = CaseSpec(case_id="X", defect_type="Z9", sample="s", role="final", title="t",
                   purpose="p", prediction_time="p", target="t", evaluation_claim="e",
                   data_files={}, template="{{a}}", slots={"defective": {"a": "1"}})
    errors = validate_spec(bad)
    assert any("defect type" in e for e in errors)
    assert any("slots" in e for e in errors)
    assert any("provenance" in e for e in errors)


def test_versions_differ_only_in_slots():
    for spec in ALL_SPECS:
        d, r = spec.render_code("defective"), spec.render_code("repaired")
        assert d != r, spec.case_id
        assert spec.template.count("{{") == len(spec.slots["defective"])


def test_prompts_carry_no_private_truth():
    for row in _manifest():
        packet = (runner.PACKETS / f"{row['packet_id']}.md").read_text()
        prompt = runner.user_prompt(packet)
        for key in ("expected_finding", "mechanism"):  # location points into code by design
            assert row[key] not in prompt
        assert row["case_id"] not in prompt
        low = prompt.lower()
        for w in FORBIDDEN_WORDS:
            assert w not in low, (row["packet_id"], w)


def test_packet_hash_mismatch_is_rejected(tmp_path, monkeypatch):
    row = _manifest()[0]
    req = {"request_id": "x__m__r1", "packet_id": row["packet_id"], "model_id": "gemma3-12b",
           "repeat": 1, "packet_sha256": "0" * 64}
    monkeypatch.setattr(runner, "RAW", tmp_path)
    with pytest.raises(RuntimeError, match="hash mismatch"):
        runner.run_request(req, "development")


def test_existing_ok_response_is_never_overwritten(tmp_path, monkeypatch):
    row = _manifest()[0]
    req = {"request_id": "keep__m__r1", "packet_id": row["packet_id"], "model_id": "gemma3-12b",
           "repeat": 1, "packet_sha256": row["packet_sha256"]}
    monkeypatch.setattr(runner, "RAW", tmp_path)
    (tmp_path / "development").mkdir()
    saved = {**req, "transport_status": "ok", "raw_text": "ORIGINAL"}
    (tmp_path / "development" / "keep__m__r1.json").write_text(json.dumps(saved))
    monkeypatch.setitem(runner.ADAPTERS, "ollama",
                        lambda cfg, p: pytest.fail("adapter must not be called"))
    assert runner.run_request(req, "development")["raw_text"] == "ORIGINAL"


def test_transport_failures_are_recorded_not_hidden(tmp_path, monkeypatch):
    row = _manifest()[0]
    req = {"request_id": "fail__m__r1", "packet_id": row["packet_id"], "model_id": "gemma3-12b",
           "repeat": 1, "packet_sha256": row["packet_sha256"]}
    monkeypatch.setattr(runner, "RAW", tmp_path)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)

    def boom(cfg, p):
        raise RuntimeError("connection refused")

    monkeypatch.setitem(runner.ADAPTERS, "ollama", boom)
    rec = runner.run_request(req, "development")
    assert rec["transport_status"] == "failed"
    assert len(rec["attempts"]) == runner.MAX_ATTEMPTS
    assert "raw_text" not in rec and "parsed" not in rec


def test_parse_review_keeps_malformed_visible():
    assert runner.parse_review('{"issues": []}')[0] == "ok"
    assert runner.parse_review('```json\n{"issues": []}\n```')[0] == "ok"
    assert runner.parse_review('Sure! {"issues": []} done')[0] == "ok_extracted"
    assert runner.parse_review("no json here")[0] == "malformed"
    assert runner.parse_review('{"a": 1, }')[1] == {"a": 1}
    assert runner.parse_review(r'''{"a": "it\'s"}''')[1] == {"a": "it's"}


def test_schedule_is_deterministic_and_complete():
    _manifest()
    a = runner.build_schedule("final", 3, list(runner.MODELS))
    b = runner.build_schedule("final", 3, list(runner.MODELS))
    assert [r["request_id"] for r in a] == [r["request_id"] for r in b]
    assert len(a) == 16 * 4 * 3
    assert len({r["request_id"] for r in a}) == len(a)
