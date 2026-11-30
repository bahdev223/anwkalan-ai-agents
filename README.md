# ANW KALAN AI Agents

Provider-independent educational agent runtime: orchestration, tools, workflows and voice adapters.

**Status: pre-alpha, partial extraction.** The original N'kalan TaskEnvelope is now available as a Python module, with synthetic tests. It carries pedagogical decisions and autonomy restrictions; it is not an autonomous agent by itself.

The agent service uses FastAPI. ANW KALAN Engine owns pedagogical rules; agents consume versioned contracts. The main education platform must continue working when agents or model providers are unavailable.

```bash
pip install -e '.[test]'
pytest
```

See [TaskEnvelope](docs/task-envelope.md) and [architecture](docs/architecture.md). The service is not ready for live traffic. No production data, secrets, private prompts or customer-specific configuration belong here.

License selection and third-party rights review are pending before the first licensed release.
