from cli import parse_args


def test_cli_accepts_legacy_commands():
    assert parse_args(["build-index"]).command == "build-index"
    assert parse_args(["ask", "question"]).command == "ask"
    assert parse_args(["chat"]).command == "chat"


def test_cli_defaults_to_safe_threshold_enabled():
    args = parse_args(["ask", "question"])

    assert args.no_score_threshold is False
    assert args.score_threshold is None


def test_cli_can_disable_threshold():
    args = parse_args(["--no-score-threshold", "ask", "question"])

    assert args.no_score_threshold is True


def test_web_command_disables_streamlit_usage_prompt(monkeypatch):
    captured = {}

    def fake_run(command, check):
        captured["command"] = command
        captured["check"] = check

    monkeypatch.setattr("cli.subprocess.run", fake_run)

    from cli import run_web

    run_web()

    assert "--server.headless" in captured["command"]
    assert "true" in captured["command"]
    assert "--browser.gatherUsageStats" in captured["command"]
    assert "false" in captured["command"]
    assert captured["check"] is False


def test_cli_accepts_reranker_model_path():
    from cli import build_config

    args = parse_args(["--enable-reranker", "--reranker-model-path", "local-reranker", "ask", "question"])
    config = build_config(args)

    assert config.enable_reranker is True
    assert config.reranker_model_path == "local-reranker"
