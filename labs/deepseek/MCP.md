# First native MCP business tool

This offline lab verifies the installed DeepSeek Harness SDK 0.2.2rc2, its native MCP client and the actual deterministic Engine. The model's Messages SSE responses are scripted; no live model inference, network egress or production data. The minimal stdio fixture supports one read-only tool, calls the existing typed registry, and delegates to the original Engine. It is intentionally not a production MCP implementation.

Pinned source revisions: Engine 5d0303b6f3707f3f8eca7e3b9abc2047d768f07f; AI Agents 07ca782776bdaf8889aab1d62fc8c13b3d348980. Use separate clean public checkouts at those revisions.

```sh
docker build -t anwkalan-dsh-lab:0.2.2rc2 labs/deepseek
python3 labs/deepseek/bootstrap_mcp.py /path/to/pinned-engine /path/to/pinned-agents > /tmp/anw-mcp-lab.py
timeout 65 docker run --rm -i --network none --read-only \
  --tmpfs /tmp:rw,exec,nosuid,nodev,size=256m --cpus 1 --memory 1200m \
  --pids-limit 128 --cap-drop ALL --security-opt no-new-privileges \
  anwkalan-dsh-lab:0.2.2rc2 python -u - < /tmp/anw-mcp-lab.py
```

Observed on 2026-11-30: NATIVE_MCP_ENGINE_PASS, two requests to /v1/messages with max_tokens=128 per request, tool result GIVE_HINT/SECOND_FAILURE/primary-mali-v1, reveal_answer=false, completed scripted output. Native discovery exposes mcp__pedagogy__decide and three generic MCP resource tools (list_mcp_resources, read_mcp_resource, list_mcp_resource_templates); the fixture advertises no resources and rejects unknown methods/tools. The initial allowlist assertion failed because the resource tool names differed; the corrected exact allowlist passed.

Production must derive outcome and consecutive failures from verified server evidence, not trust model arguments; the synthetic fixture permits model-proposed values for interoperability only. A per-request cap does not bound total cost. Remaining work: real MCP SDK/service, trusted task-scoped authorization and context, cumulative budgets, cancellation, live provider test with dedicated credential, output review and production integration. No claim of real-model autonomous reasoning or scientific validity.

Reference: https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md
