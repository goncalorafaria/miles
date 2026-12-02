# Evaluate TMax on TBLite through LiteRegistry

Run this example on one evaluator host with access to a LiteRegistry gateway serving shared Podman workers. By default, inference also goes through this gateway. The model and Podman services can run elsewhere. From the MILES repository root, run

```bash
cd examples/tmax/tblite_eval
uv run --no-project --python 3.12 --with-requirements requirements.txt python run_eval.py \
    --gateway "$GATEWAY_URL" --model "$MODEL_ID" --output jobs/tblite
```

For direct SGLang inference, add `--sglang-url` with the server’s OpenAI API
base and use the model ID advertised by that server. For example:

```bash
MODEL_ID=$(curl -fsS "$SGLANG_URL/models" | jq -er '.data[0].id')
uv run --no-project --python 3.12 --with-requirements requirements.txt python run_eval.py \
    --gateway "$GATEWAY_URL" --sglang-url "$SGLANG_URL" --model "$MODEL_ID" --output jobs/tblite-direct
```

Set `SGLANG_URL` to a URL ending in `/v1`. All shards use that endpoint.
Podman sessions still go through LiteRegistry.

Eight local Harbor processes each run up to 32 concurrent trials by default. Use
`--shards` and `--per-shard` to change those counts. Each trial gets its own
Podman session and sends the same session ID on every gateway-routed inference request.
The example extends the pinned upstream TMax agent for this gateway.

The bundled manifest selects 98 tasks from OpenThoughts TBLite 2.0 and specifies
their prebuilt images and working directories. Use `--manifest` for another
selection. The default is five attempts per task at temperature zero. The
launcher retries ungraded trials and writes combined pass@1 and pass@5 to
`metrics.json` after every task has its requested grades. A positive verifier
reward counts as a pass.
