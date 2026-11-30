# Native DeepSeek Harness offline laboratory

Build the isolated image, then run the native SDK with no external network or host mounts:

```sh
docker build -t anwkalan-dsh-lab:0.2.2rc2 labs/deepseek
timeout 60 docker run --rm -i --network none --read-only \
  --tmpfs /tmp:rw,exec,nosuid,nodev,size=256m \
  --cpus 1 --memory 1200m --pids-limit 128 \
  --cap-drop ALL --security-opt no-new-privileges \
  anwkalan-dsh-lab:0.2.2rc2 python -u - < labs/deepseek/smoke.py
```

The installation downloads packages during the build; the actual smoke test is offline and runs as uid 65534. The local HTTP server implements synthetic Messages-style SSE, with no real model or credentials. The initial chat-completions fixture failed because this SDK actually requests /v1/messages; the corrected native smoke test completed.

Observed on the isolated Contabo lab, 2026-11-30: six disabled plugins in the dumped configuration; one model request, no model-facing tools, max_tokens=128, request keys max_tokens/messages/model/output_config/stream/system/thinking; completed response "Compte chaque objet une seule fois." No live provider calls, no production data or changes. A test fixture is not evidence of pedagogical reasoning by the real model. The prompt is not an enforcement boundary. A live limited credential, provider endpoint/egress restrictions, turn deadline and cumulative usage limits, native business tools, and output review remain required. The token cap on one model request is not a global run budget.
