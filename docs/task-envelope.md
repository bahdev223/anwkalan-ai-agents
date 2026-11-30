# TaskEnvelope — initial extraction

The existing N'kalan task envelope compiles the pedagogical decision and selected learner context into a structured interaction request. It separates the pedagogical authority from the agent's expression, and preserves assistance restrictions during autonomy checks.

Provenance: original `nkalan/task_envelope.py` at backend revision `d9778aa2090621c48de2fb2cea6c844602c1b71a`, copied without behavioral changes. The original code is independent of Django and external model providers.

The token budget is an instruction, not an enforced limit. The original implementation also forwards selected step dictionaries, goal titles and user messages. A trusted adapter must validate schemas, minimize personal data and enforce payload limits before using a model provider. An envelope alone is not a prompt-injection defense or authorization boundary.

The Django context broker remains private and is not extracted. No live learner data, private prompts, credentials or model requests are included. The FastAPI readiness endpoint intentionally remains 503 until the agent runtime and provider integration are implemented and validated.
