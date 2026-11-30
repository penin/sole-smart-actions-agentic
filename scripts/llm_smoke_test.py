"""Minimal live check of the configured LLM provider: connectivity, then native tool calling.

    python -m scripts.llm_smoke_test                 # uses .env / environment (LLM_PROVIDER, keys, model)
    python -m scripts.llm_smoke_test --list-models   # Parley/OpenAI: GET {base_url}/models (free)

Makes at most TWO small requests (about a few hundred tokens each) and prints tokens, latency and the estimated cost.
The key is never printed. Run it once after setting PARLEY_API_KEY; it does not run in the automated tests.
"""

from __future__ import annotations

import argparse
import json
import sys

import httpx

from sole_smart_actions.agent.providers import LLMRequest, Message, ProviderError, ToolSpec, make_provider
from sole_smart_actions.agent.providers.base import tls_context
from sole_smart_actions.agent.settings import Settings
from sole_smart_actions.monitoring import estimate_cost


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args(argv)
    s = Settings.from_env()
    print("Configuration:", json.dumps(s.describe()))
    if s.provider == "mock":
        print("LLM_PROVIDER is 'mock': nothing to test live. Set LLM_PROVIDER=parley and PARLEY_API_KEY in .env.")
        return 1
    if args.list_models:
        base, key = ((s.parley_base_url, s.parley_api_key) if s.provider == "parley" else (s.openai_base_url, s.openai_api_key))
        r = httpx.get(f"{base.rstrip('/')}/models", headers={"Authorization": f"Bearer {key}"}, timeout=s.timeout_seconds,
                      verify=tls_context())
        print(f"GET /models -> HTTP {r.status_code}")
        if r.status_code == 200:
            for m in (r.json().get("data") or []):
                print("  ", m.get("id"))
        return 0 if r.status_code == 200 else 1
    try:
        p = make_provider(s)
    except ProviderError as exc:
        print("Configuration error:", exc.message)
        return 1
    ok = True
    # 1. connectivity: one short completion, no tools
    for label, req in [
        ("connectivity", LLMRequest(system="Reply with the single word: ready.", messages=[Message("user", "Status?")],
                                    tools=[], max_output_tokens=10)),
        ("native tool calling", LLMRequest(
            system="You are a test. Call the get_time tool for Suva, then stop.",
            messages=[Message("user", "What time is it in Suva?")], max_output_tokens=60,
            tools=[ToolSpec("get_time", "Current time in a city.", {"type": "object", "additionalProperties": False,
                                                                    "properties": {"city": {"type": "string"}},
                                                                    "required": ["city"]})])),
    ]:
        try:
            r = p.complete(req)
        except ProviderError as exc:
            print(f"[{label}] FAILED: {exc.kind}: {exc.message}")
            ok = False
            continue
        cost = estimate_cost(r.usage.to_dict(), r.provider, r.model).to_dict()
        print(f"[{label}] OK in {r.latency_ms:.0f} ms, model {r.model}; usage {r.usage.to_dict()}; estimated cost {cost}")
        if label == "connectivity":
            print("   reply:", (r.text or "").strip()[:80])
        else:
            if r.tool_calls and r.tool_calls[0].name == "get_time":
                print("   native tool call:", r.tool_calls[0].name, r.tool_calls[0].arguments)
            else:
                ok = False
                print("   NO native tool call returned (finish_reason=%s). Text: %s" % (r.finish_reason, (r.text or "")[:120]))
                print("   This model/endpoint may not support native tools; try another PARLEY_MODEL or format.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
