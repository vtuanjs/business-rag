"""Tests for `evals.loader` (reads `data/evals/*.yaml` into `EvalCase`s)."""

import pytest

from evals.loader import EVALS_DIR, load_eval_cases
from evals.runner import GOLDEN_SET


class TestLoader:
    def test_all_case_files_match_their_filenames(self):
        cases = load_eval_cases()
        assert {p.stem for p in EVALS_DIR.glob("*.yaml")} == {case.id for case in cases}

    def test_load_eval_cases_returns_valid_cases(self):
        cases = load_eval_cases()
        assert cases
        for case in cases:
            assert case.question.strip()
            assert case.criteria

    def test_golden_set_is_sourced_from_the_data_files(self):
        assert {case.id for case in GOLDEN_SET} == {p.stem for p in EVALS_DIR.glob("*.yaml")}

    def test_mismatched_id_in_file_content_is_rejected(self, tmp_path, monkeypatch):
        import evals.loader as loader_module

        monkeypatch.setattr(loader_module, "EVALS_DIR", tmp_path)
        (tmp_path / "bad-case.yaml").write_text(
            "id: some-other-id\ntask: chat\nquestion: q\ncriteria: [stays_on_topic]\n"
        )
        with pytest.raises(ValueError, match="doesn't match its filename"):
            loader_module.load_eval_cases()
