from pathlib import Path

from click.testing import CliRunner

from northstar.cli import main


def test_inspect_data_cli() -> None:
    r = CliRunner().invoke(main, ["inspect-data"])
    assert r.exit_code == 0, r.output


def test_smoke_evaluate_writes_labelled_report(tmp_path: Path) -> None:
    out = tmp_path / "r.md"
    r = CliRunner().invoke(main, ["--smoke", "evaluate", "--output", str(out)])
    assert r.exit_code == 0, r.output
    text = out.read_text()
    assert "SMOKE RUN" in text and "## 4. Retrieval" in text and "Paired comparison" in text


def test_ask_retrieve_calibrate_smoke(tmp_path: Path) -> None:
    runner = CliRunner()
    r = runner.invoke(
        main, ["--smoke", "ask", "--system", "rag-lora", "How long does express shipping take?"]
    )
    assert r.exit_code == 0 and '"status": "answered"' in r.output, r.output
    r = runner.invoke(main, ["--smoke", "retrieve", "How long does express shipping take?"])
    assert r.exit_code == 0 and "hits" in r.output
    r = runner.invoke(main, ["--smoke", "calibrate"])
    assert r.exit_code == 0 and "chosen threshold" in r.output
