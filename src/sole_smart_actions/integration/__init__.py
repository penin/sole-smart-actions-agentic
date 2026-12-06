"""Production integration layer (``/api/v1``): a stable, versioned contract over the SAME agent orchestration the demo
uses. Nothing here is a second agent: requests are authenticated, bound to a customer session, normalised and passed
to ``SoleAssistant.handle``; agent responses are normalised into the external envelope.

Modules: ``config`` (environment), ``auth`` (mock / JWT, fail closed), ``state`` (sessions, interactions, request
deduplication, locks, limits), ``contract`` (external schemas), ``normalize`` (agent response -> envelope),
``telemetry`` (structured request logs).
"""
