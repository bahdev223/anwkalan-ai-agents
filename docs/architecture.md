# Architecture — AI Agents

## Responsibilities

Agent runtime, orchestration, tutor and content workflows, scoped tools, context and memory ports, provider interfaces (text, speech, vision), asynchronous job lifecycle, observability and cancellation. The Engine owns educational rules, methods and KLL; the agents consume its versioned contracts.

## Boundaries and resilience

Use pure Python application logic and dependency inversion; FastAPI is the HTTP adapter. Model providers are replaceable implementations of narrow ports. Django retains user identity, official records, entitlements and customer policies. No direct access to the Django database, arbitrary tools or production secrets. Tools require explicit capability scopes and validation; consequential actions require the appropriate authorization. Minimize personal data sent to providers.

Run the API and workers independently, with bounded concurrency, deadlines, idempotency, retry limits, failure isolation, and durable task status. Use separate queues for heavy jobs. No configured provider means unavailable, not invented results. When agents are down, users can still authenticate, consult existing courses and use classical learning functions. The Engine must not depend on the agent service.

## Extraction gates

Inventory nkalan, ai_gateway and related workflow code. Separate pure orchestration from Django ORM and project policy. Review ownership, dependencies, prompt sensitivity, secrets and sample data before publishing. Use synthetic fixtures and compare against existing behavior. Introduce a feature-flagged Django adapter only after contract and outage tests.

This foundation is not a functioning autonomous agent yet. Apache-2.0 is proposed, subject to maintainer approval and dependency review.
