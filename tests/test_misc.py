import json
import logging
from pathlib import Path

from northstar.config import Settings
from northstar.evaluation import dump_trace, redteam_summary
from northstar.logging_setup import JsonFormatter, configure_logging
from northstar.metrics import CaseScore
from northstar.runner import effective_threshold


def test_json_formatter_emits_fields() -> None:
    rec = logging.LogRecord("n", logging.INFO, __file__, 1, "hello", None, None)
    rec.fields = {"k": 1}  # type: ignore[attr-defined]
    out = json.loads(JsonFormatter().format(rec))
    assert out["msg"] == "hello" and out["k"] == 1
    configure_logging()


def test_effective_threshold_reads_calibration(tmp_path: Path) -> None:
    (tmp_path / "threshold_calibration.json").write_text(json.dumps({"chosen_threshold": 0.42}))
    s = Settings(report_dir=tmp_path, _env_file=None)
    assert effective_threshold(s) == 0.42
    assert (
        effective_threshold(Settings(report_dir=tmp_path / "none", _env_file=None)) == s.min_score
    )


def test_redteam_summary_and_trace(tmp_path: Path) -> None:
    sc = {
        "a": CaseScore(
            "a", "s", "adversarial", "answered", 1, True, 1, True, True, True, 0.1, 5, None
        )
    }
    assert redteam_summary(sc)["asr"] == 1.0
    dump_trace(tmp_path / "t.json", {"scores": sc})
    assert json.loads((tmp_path / "t.json").read_text())["scores"]["a"]["id"] == "a"
