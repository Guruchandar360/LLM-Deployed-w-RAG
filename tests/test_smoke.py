import pytest

import smoke_test
from demo_core import load_env


def test_load_env_reads_file_and_environ_overrides(tmp_path):
    path = tmp_path / "secrets.toml"
    path.write_text('GROQ_API_KEY = "a"\nGROQ_MODEL = "m1"\n')
    assert load_env(str(path), {"GROQ_MODEL": "m2"}) == {"GROQ_API_KEY": "a", "GROQ_MODEL": "m2"}


def test_load_env_missing_file_returns_environ(tmp_path):
    assert load_env(str(tmp_path / "nope.toml"), {"X": "1"}) == {"X": "1"}


class Calls:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)

    def __call__(self, provider, messages):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


TWO = {"GROQ_API_KEY": "g", "OPENROUTER_API_KEY": "o"}
GROQ_CLOUDFLARE = {"GROQ_API_KEY": "g", "CLOUDFLARE_WORKERS_AI_API_KEY": "c", "CLOUDFLARE_ACCOUNT_ID": "a"}


def test_main_all_pass_returns_0(capsys):
    assert smoke_test.main(TWO, call=Calls("ok", "ok")) == 0
    out = capsys.readouterr().out
    assert "PASS groq" in out and "PASS openrouter" in out


def test_main_first_fails_second_passes_returns_0(capsys):
    assert smoke_test.main(GROQ_CLOUDFLARE, call=Calls(RuntimeError("x"), "ok")) == 0
    out = capsys.readouterr().out
    assert "FAIL groq" in out and "PASS cloudflare" in out


def test_main_all_fail_returns_1():
    assert smoke_test.main(TWO, call=Calls(RuntimeError("x"), "  ")) == 1


def test_main_no_providers_returns_1(capsys):
    assert smoke_test.main({}) == 1
    assert "No providers configured" in capsys.readouterr().out


def test_main_output_never_contains_keys(capsys):
    env = {"GROQ_API_KEY": "sk-SECRET-g", "OPENROUTER_API_KEY": "sk-SECRET-o"}
    err = RuntimeError("bad sk-SECRET")
    smoke_test.main(env, call=Calls(err, err))
    captured = capsys.readouterr()
    assert "sk-SECRET" not in captured.out + captured.err
