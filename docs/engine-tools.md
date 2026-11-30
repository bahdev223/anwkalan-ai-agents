# Task-scoped educational tools — initial library

Four tools use the actual deterministic Engine at reference revision a485d5cd1acb6bcfab455ad351cac45a7355c1fd. Engine is a separate optional deployment dependency; its package is not silently installed from PyPI. Install the reviewed pinned public checkout or supply its src directory in an isolated lab.

- math.verify: bounded expression comparison in strict mode, with the historical text-equality fallback disabled; false does not distinguish inequivalence from unsupported syntax. No official grade.
- pedagogy.decide: reads a trusted snapshot and ignores model-proposed evidence by rejecting all arguments.
- mastery.calculate: previews effective attempt score and retention factor; not official mastery and not a calibrated probability.
- kll.compile: compiles a preselected trusted source, returns a bounded summary and integrity digest, never publishes or verifies physical assets.

A new scope per task freezes inputs before the model runs, enumerates only explicitly granted tools, denies assistance in autonomy checks and limits all invocation attempts (including invalid/denied attempts). The caller is responsible for deriving context and grants from authenticated server policy, not HTTP or model claims. This is not a complete authorization system or an execution deadline. Mathematical and KLL workloads still require process isolation, CPU/RAM/time limits, and validation before publishing. The model must not receive unrestricted math checks during an independent assessment. No learner database, document paths, credentials, network calls, or official writes are introduced. Assessment persistence, document extraction, knowledge and planning remain pending.

The earlier MCP fixture deliberately accepts synthetic evidence from a scripted model and remains a laboratory-only interoperability test. This library supersedes that design for future production tool scopes, but is not wired into that fixture or any live native harness yet.

Test with `PYTHONPATH=/path/to/engine/src:/path/to/agents/src ANW_ENGINE_FIXTURES=/path/to/engine/specifications/kll pytest` after installing the projects' test dependencies. Tests use actual original KLL fixtures and Engine algorithms. No provider calls are necessary.
