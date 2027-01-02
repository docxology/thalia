"""Tests for the THALIA query CLI (Zero-Mock)."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from src.cli import build_parser, main, resolve_config, run_query
from src.config import default_config
from src.llm import CallableLM

SESSION = "User: my wifi password is bluefish42\nAssistant: noted"

_ENV_KEYS = (
    "THALIA_TOP_K",
    "THALIA_MAX_WINDOWS",
    "THALIA_MAX_EVIDENCE",
    "THALIA_RRF_K",
    "THALIA_CONTEXT_BUDGET_TOKENS",
    "THALIA_LEXICAL_WEIGHT",
    "THALIA_SEMANTIC_WEIGHT",
    "THALIA_ADAPTIVE_WINDOWS",
    "THALIA_ADAPTIVE_WINDOW_RATIO",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


class TestRunQuery:
    def test_returns_expected_keys(self):
        result = run_query("what is the wifi password", SESSION)
        for key in ("answer", "task_category", "delivery_mode", "citations", "ranked_evidence", "inspector_metadata"):
            assert key in result

    def test_grounds_in_history(self):
        result = run_query("what is the wifi password", SESSION)
        assert "wifi" in result["answer"].lower()

    def test_accepts_real_callable_lm(self):
        # A real (non-default) LM flows through run_query end-to-end.
        lm = CallableLM(lambda prompt: "FIXED-ANSWER")
        result = run_query("anything", SESSION, lm=lm)
        assert result["answer"] == "FIXED-ANSWER"


class TestOutputToDict:
    def test_serialisable(self):
        result = run_query("what is the wifi password", SESSION)
        json.dumps(result)  # must not raise


class TestParser:
    def test_parses_demo_flag(self):
        args = build_parser().parse_args(["--demo"])
        assert args.demo is True and args.query is None

    def test_parses_flags(self):
        args = build_parser().parse_args(["--query", "q", "--top-k", "3"])
        assert args.query == "q" and args.top_k == 3 and args.demo is False


class TestResolveConfig:
    def test_defaults(self):
        args = build_parser().parse_args(["--query", "q"])
        assert resolve_config(args) == default_config()

    def test_flag_override(self):
        args = build_parser().parse_args(["--query", "q", "--top-k", "2", "--max-evidence", "1"])
        cfg = resolve_config(args)
        assert cfg.top_k == 2 and cfg.max_evidence == 1

    def test_env_applied(self, monkeypatch):
        monkeypatch.setenv("THALIA_TOP_K", "5")
        args = build_parser().parse_args(["--query", "q"])
        assert resolve_config(args).top_k == 5

    def test_flag_beats_env(self, monkeypatch):
        monkeypatch.setenv("THALIA_TOP_K", "5")
        args = build_parser().parse_args(["--query", "q", "--top-k", "3"])
        assert resolve_config(args).top_k == 3

    def test_config_file(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("top_k: 6\n")
        args = build_parser().parse_args(["--query", "q", "--config", str(path)])
        assert resolve_config(args).top_k == 6


class TestMain:
    def test_json_output(self, capsys):
        code = main(["--query", "what is the wifi password", "--session-history", SESSION, "--json"])
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert "answer" in payload

    def test_text_output(self, capsys):
        code = main(["--query", "what is the wifi password", "--session-history", SESSION])
        assert code == 0
        assert "answer:" in capsys.readouterr().out

    def test_session_file(self, tmp_path, capsys):
        path = tmp_path / "hist.txt"
        path.write_text(SESSION)
        code = main(["--query", "what is the wifi password", "--session-file", str(path)])
        assert code == 0
        assert "wifi" in capsys.readouterr().out.lower()

    def test_utf8_inputs_work_in_a_non_utf8_locale(self, tmp_path):
        session = tmp_path / "session.txt"
        session.write_text("User: The shop name is Café Zéphyr.\n", encoding="utf-8")
        config = tmp_path / "config.yaml"
        config.write_text("# Café example\ntop_k: 2\n", encoding="utf-8")

        result = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8=0",
                "-c",
                "from src.cli import main; raise SystemExit(main())",
                "--query",
                "What is the shop name?",
                "--session-file",
                str(session),
                "--config",
                str(config),
                "--json",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env={
                **os.environ,
                "LC_ALL": "C",
                "PYTHONCOERCECLOCALE": "0",
                "PYTHONIOENCODING": "utf-8",
            },
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )

        assert result.returncode == 0, result.stderr
        payload = json.loads(result.stdout)
        assert "Café Zéphyr" in json.dumps(payload, ensure_ascii=False)

    def test_bare_main_prints_help_without_running_demo(self, capsys):
        code = main([])
        assert code == 0
        out = capsys.readouterr().out
        assert "usage: thalia" in out
        assert "--query" in out and "--demo" in out
        assert "bluefish42" not in out

    def test_demo_flag_runs_deterministic_demo(self, capsys):
        code = main(["--demo"])
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert "bluefish42" in payload["answer"]

    def test_flags_without_query_or_demo_exit_2(self):
        with pytest.raises(SystemExit) as excinfo:
            main(["--top-k", "3"])
        assert excinfo.value.code == 2

    def test_demo_and_query_mutually_exclusive(self):
        with pytest.raises(SystemExit) as excinfo:
            main(["--demo", "--query", "what is the wifi password"])
        assert excinfo.value.code == 2


class TestExtendedParserFlags:
    _ENV_KEYS = (
        "THALIA_RERANK",
        "THALIA_MMR_LAMBDA",
        "THALIA_VERIFY",
        "THALIA_GROUNDING_THRESHOLD",
        "THALIA_PARTITION_THRESHOLD",
        "THALIA_PARTITION_SIZE",
        "THALIA_QUERY_EXPANSION",
        "THALIA_RECENCY_WEIGHT",
        "THALIA_RECALL_MEMORY",
        "THALIA_ADAPTIVE_WINDOWS",
        "THALIA_ADAPTIVE_WINDOW_RATIO",
    )

    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch):
        for key in self._ENV_KEYS:
            monkeypatch.delenv(key, raising=False)

    def test_rerank_choice(self):
        args = build_parser().parse_args(["--query", "q", "--rerank", "mmr"])
        assert args.rerank == "mmr"

    def test_rerank_rejects_invalid(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--query", "q", "--rerank", "turbo"])

    def test_verify_flag(self):
        args = build_parser().parse_args(["--query", "q", "--verify"])
        assert args.verify is True

    def test_rerank_override(self):
        args = build_parser().parse_args(["--query", "q", "--rerank", "mmr"])
        assert resolve_config(args).rerank == "mmr"

    def test_mmr_lambda_override(self):
        args = build_parser().parse_args(["--query", "q", "--mmr-lambda", "0.5"])
        assert resolve_config(args).mmr_lambda == 0.5

    def test_verify_override(self):
        args = build_parser().parse_args(["--query", "q", "--verify"])
        assert resolve_config(args).verify is True

    def test_query_expansion_flag(self):
        args = build_parser().parse_args(["--query", "q", "--query-expansion"])
        assert resolve_config(args).query_expansion is True

    def test_recency_weight_flag(self):
        args = build_parser().parse_args(["--query", "q", "--recency-weight", "0.5"])
        assert resolve_config(args).recency_weight == 0.5

    def test_recall_memory_flag(self):
        args = build_parser().parse_args(["--query", "q", "--recall-memory"])
        assert resolve_config(args).recall_memory is True

    def test_adaptive_window_flags(self):
        args = build_parser().parse_args(["--query", "q", "--adaptive-windows", "--adaptive-window-ratio", "9"])
        cfg = resolve_config(args)
        assert cfg.adaptive_windows is True
        assert cfg.adaptive_window_ratio == 9

    def test_adaptive_flags_beat_env(self, monkeypatch):
        monkeypatch.setenv("THALIA_ADAPTIVE_WINDOWS", "false")
        monkeypatch.setenv("THALIA_ADAPTIVE_WINDOW_RATIO", "4")
        args = build_parser().parse_args(["--query", "q", "--adaptive-windows", "--adaptive-window-ratio", "8"])
        cfg = resolve_config(args)
        assert cfg.adaptive_windows is True
        assert cfg.adaptive_window_ratio == 8

    @pytest.mark.parametrize(
        "field", ["verify", "query_expansion", "recall_memory", "adaptive_windows"]
    )
    def test_negative_flag_overrides_enabled_environment_and_file(self, field, monkeypatch, tmp_path):
        path = tmp_path / "enabled.yaml"
        path.write_text(f"{field}: true\n")
        monkeypatch.setenv(f"THALIA_{field.upper()}", "true")
        flag = "--no-" + field.replace("_", "-")
        args = build_parser().parse_args(["--query", "q", "--config", str(path), flag])
        assert getattr(resolve_config(args), field) is False

    @pytest.mark.parametrize(
        "field", ["verify", "query_expansion", "recall_memory", "adaptive_windows"]
    )
    def test_omitted_boolean_retains_enabled_file(self, field, tmp_path):
        path = tmp_path / "enabled.yaml"
        path.write_text(f"{field}: true\n")
        args = build_parser().parse_args(["--query", "q", "--config", str(path)])
        assert getattr(resolve_config(args), field) is True

    def test_negative_verify_prevents_unwanted_second_completion(self, monkeypatch):
        monkeypatch.setenv("THALIA_VERIFY", "true")
        calls: list[str] = []

        def complete(prompt: str) -> str:
            calls.append(prompt)
            return "unrelated astronomy"

        args = build_parser().parse_args(["--query", "wifi password", "--no-verify"])
        result = run_query(args.query, SESSION, config=resolve_config(args), lm=CallableLM(complete))
        assert result["answer"] == "unrelated astronomy"
        assert len(calls) == 1
