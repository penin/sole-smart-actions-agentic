"""Export the /api/v1 OpenAPI specification to docs/integration/openapi.json (no server, no LLM, no model loading).

    .venv\\Scripts\\python scripts\\export_openapi.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo" / "backend"))

PUBLIC = {"/api/v1/health", "/api/v1/ready", "/api/v1/capabilities"}

EXAMPLES = {
    "/api/v1/chat": {
        "recipient_selection": {"summary": "Two contacts match: the customer chooses", "value": {
            "session_id": "ses_abc", "request_id": "req-0001", "message": "Send $50 to Jone from my Groceries bucket",
            "language": "auto", "input_method": "text"}},
        "budget": {"summary": "Budget plan (planning only)", "value": {
            "session_id": "ses_abc", "request_id": "req-0002", "message": "I get paid $800 every fortnight. I want to "
            "set aside $200 for rent, $100 for groceries, $50 for electricity, $80 for tithe and $100 for savings.",
            "language": "auto", "input_method": "text"}},
        "itaukei": {"summary": "iTaukei (wording pending fluent-speaker review)", "value": {
            "session_id": "ses_abc", "request_id": "req-0003", "message": "Au via vakauta e $50 vei Mere",
            "language": "auto", "input_method": "speech"}}},
    "/api/v1/interactions": {
        "select_recipient": {"summary": "Choose an offered recipient", "value": {
            "session_id": "ses_abc", "request_id": "req-0004", "interaction_id": "int_xyz", "action": "select_recipient",
            "data": {"option_id": "CON-102"}}},
        "update_budget_allocation": {"summary": "Change a budget line", "value": {
            "session_id": "ses_abc", "request_id": "req-0005", "interaction_id": "int_xyz",
            "action": "update_budget_allocation", "data": {"line_id": "L2", "amount": "150.00"}}},
        "fund_budget": {"summary": "Prepare the funding draft (Sole confirms and executes)", "value": {
            "session_id": "ses_abc", "request_id": "req-0006", "interaction_id": "int_xyz", "action": "fund_budget",
            "data": {"source_option_id": "BKT-501", "scope": "all"}}}},
}


def build() -> dict:
    from main import create_app
    from sole_smart_actions.integration.config import IntegrationSettings
    app = create_app(integration_settings=IntegrationSettings(docs_enabled=True))
    spec = app.openapi()
    spec["paths"] = {p: v for p, v in spec["paths"].items() if p.startswith("/api/v1/")}
    spec["info"] = {"title": "Sole Smart Actions API", "version": "v1",
                    "description": "Conversational banking, financial management and customer support for the Sole "
                                   "application. Drafts only: Sole's application confirms, authorises (PIN) and "
                                   "executes. See docs/integration/SOLE_SMART_ACTIONS_API.md."}
    spec["servers"] = [{"url": "http://127.0.0.1:8000", "description": "local development"}]
    comps = spec.setdefault("components", {})
    comps["securitySchemes"] = {"SoleBearer": {
        "type": "http", "scheme": "bearer", "bearerFormat": "JWT",
        "description": "Integration mode: a signed token from Sole (issuer, audience, expiry, scope and customer claim "
                       "verified). Local mock mode: 'Bearer mock:<CUSTOMER_ID>' for configured synthetic customers."}}
    for path, ops in spec["paths"].items():
        for op in ops.values():
            op["parameters"] = [p for p in op.get("parameters", []) if p.get("name") != "authorization"]
            if path not in PUBLIC:
                op["security"] = [{"SoleBearer": []}]
            ex = EXAMPLES.get(path)
            body = (op.get("requestBody") or {}).get("content", {}).get("application/json")
            if ex and body is not None:
                body["examples"] = ex
    used = json.dumps(spec["paths"])
    schemas = comps.get("schemas", {})
    keep, changed = set(), True
    while changed:                                     # drop schemas only used by demo endpoints
        changed = False
        text = used + json.dumps({k: schemas[k] for k in keep})
        for name in schemas:
            if name not in keep and f"#/components/schemas/{name}\"" in text:
                keep.add(name)
                changed = True
    comps["schemas"] = {k: schemas[k] for k in sorted(keep)}
    return spec


def main() -> int:
    spec = build()
    out = ROOT / "docs" / "integration" / "openapi.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(spec['paths'])} paths, {len(spec['components']['schemas'])} schemas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
