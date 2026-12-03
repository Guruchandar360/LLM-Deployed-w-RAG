"""Send one tiny request to each configured provider. Run before sending proposals.

Usage: python smoke_test.py   (reads .streamlit/secrets.toml, then environment variables)
"""

import sys
import time
from collections.abc import Callable, Mapping

import demo_core as core

PROMPT = [{"role": "user", "content": "Reply with the single word: ok"}]


def main(env: Mapping[str, str] | None = None, call: Callable | None = None) -> int:
    env = core.load_env() if env is None else env
    call = call or core.call_provider
    providers = core.providers_from_env(env)
    if not providers:
        print("No providers configured. Add keys to .streamlit/secrets.toml.")
        return 1
    passed = 0
    for provider in providers:
        start = time.monotonic()
        try:
            answer = call(provider, PROMPT)
        except Exception as exc:  # print the type only, never the text (it may echo a key)
            print(f"FAIL {provider.name} {type(exc).__name__}")
            continue
        if not answer or not answer.strip():
            print(f"FAIL {provider.name} EmptyAnswer")
            continue
        passed += 1
        print(f"PASS {provider.name} {provider.model} {time.monotonic() - start:.1f}s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(core.load_env()))
