# Models

Each model runs through its own API: Claude through the Anthropic Messages API, Gemini through
`generateContent`, and open-weights models through an OpenAI-compatible server (sglang or vLLM).

## The models

| Key | Model | Provider | Sent as `model` | `--reasoning` levels (default) | Paper settings |
|---|---|---|---|---|---|
| `opus-5.5` | Claude Opus 5.5 | `anthropic` | `claude-opus-5-5` | effort `low`, `medium`, `high`, `xhigh`, `max` (`high`) | `low`, `high` |
| `opus-5` | Claude Opus 5 | `anthropic` | `claude-opus-5` | effort `low`, `medium`, `high`, `xhigh`, `max` (`high`) | `low`, `high` |
| `opus-4.5` | Claude Opus 4.5 | `anthropic` | `claude-opus-4-5-20251101` | effort `low`, `medium`, `high` (`high`) | `low`, `high` |
| `sonnet-5.5` | Claude Sonnet 5.5 | `anthropic` | `claude-sonnet-5-5` | effort `low`, `medium`, `high`, `xhigh`, `max` (`high`) | `low`, `high` |
| `sonnet-5` | Claude Sonnet 5 | `anthropic` | `claude-sonnet-5` | effort `low`, `medium`, `high`, `xhigh`, `max` (`high`) | `low`, `high` |
| `haiku-5.5` | Claude Haiku 5.5 | `anthropic` | `claude-haiku-5-5` | effort `low`, `medium`, `high`, `xhigh`, `max` (`high`) | `low`, `high` |
| `gemini-4-argon` | Gemini 4 Argon | `gemini` | `gemini-4-argon` | thinking `off`, `low`, `medium`, `high`, `max` (`high`) | `low`, `high` |
| `qwen3.6-35b-a3b` | Qwen3.6-35B-A3B | `openai-chat` | `Qwen/Qwen3.6-35B-A3B` | thinking `off`, `on`, `max` (`off`) | `off`, `max` |
| `qwen3.8-27b` | Qwen3.8-27B | `openai-chat` | `Qwen/Qwen3.8-27B` | thinking `off`, `low`, `on`, `max` (`off`) | `low`, `max` |
| `qwen3.8-flash-next` | Qwen3.8-Flash-Next | `openai-chat` | `Qwen/Qwen3.8-Flash-Next` | thinking `off`, `low`, `on`, `max` (`off`) | `low`, `max` |
| `glm-5.3-flash` | GLM-5.3 Flash | `openai-chat` | `zai-org/GLM-5.3-Flash` | effort `low`, `high`, `max` (`high`) | `low`, `high` |
| `deepseek-v4.1-flash` | DeepSeek V4.1 Flash | `openai-chat` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | effort `low`, `high`, `max` (`high`) | `low`, `high` |
| `kimi-k3` | Kimi K3 | `openai-chat` | `kimi-k3` | effort `low`, `high`, `max` (`high`) | `low`, `high` |

The `openai-chat` models are self-hosted. The paper served them with sglang; vLLM also works.
Serve each under its "Sent as" name (`--served-model-name`) with its reasoning parser, and point
`OPENAI_BASE_URL` (or a models file) at the server.

## Configuration

### Environment variables

| Variable | Use |
|---|---|
| `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` | Claude key (required) and base URL |
| `GEMINI_API_KEY`, `GEMINI_BASE_URL` | Gemini key (required) and base URL |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | key (optional) and base URL of the OpenAI-compatible server |
| `AMP_ANTHROPIC_HEADERS`, `AMP_GEMINI_HEADERS`, `AMP_OPENAI_HEADERS` | JSON object of extra request headers |
| `AMP_MODELS_FILE` | a models file (below) |
| `SSL_CERT_FILE` | a CA bundle, if not the system trust store |

```bash
export ANTHROPIC_API_KEY=...            # opus-5.5
export GEMINI_API_KEY=...               # gemini-4-argon
export OPENAI_BASE_URL=http://gpu-box:30000/v1    # qwen3.8-flash-next on your sglang server
```

The model clients do not read `HTTPS_PROXY`; behind a proxy, set a reachable `base_url` in a
models file.

### Opus 5.5 through AWS Bedrock

Install `boto3` and `python-dotenv` in AMP's Python environment. Put the checkout of
`llm_providers` that exposes `aws_bedrock.invoke_anthropic_stream` on `PYTHONPATH`, then set:

```bash
export PYTHONPATH="$HOME/NLP/llm_providers${PYTHONPATH:+:$PYTHONPATH}"
export AWS_PROFILE=my-sso-profile AWS_REGION=eu-central-1
export AMP_BEDROCK_MODEL_ID='<Opus 5.5 model ID or inference profile ID/ARN>'
aws sso login --profile "$AWS_PROFILE" --use-device-code --no-browser  # for SSO over SSH
amp doctor --model opus-5.5 --skip robolab
```

For a new SSH host, copy your AWS profile configuration or run `aws configure sso` first.
Complete device authorization in your local browser; the Bedrock client does not launch one.

Use `--model opus-5.5` as usual. The opt-in uses boto3's credential chain and needs
`bedrock:InvokeModelWithResponseStream` permission. It preserves native image and tool blocks
and uses adaptive thinking without the direct Anthropic API's thinking-binding beta.
Set `AMP_BEDROCK_TRANSPORT=boto3` for AMP's bundled AWS SDK transport (requires `boto3`, no
`llm_providers` checkout). The Bedrock default is `AMP_BEDROCK_TRANSPORT=llm_providers`.
Unset `AMP_BEDROCK_MODEL_ID` to use the direct Anthropic API again.

CaP-Gym writes model token counts and estimated USD per episode to `agentic/units/*.json`.
For Claude, total input is uncached input plus cache reads and writes; thinking tokens are
already included in output. The Bedrock estimate uses AWS Standard rates, with global pricing
for `global.` profile IDs and regional pricing otherwise. It excludes guardrail charges and
cannot identify the underlying routing tier of a custom application inference profile.

### Models file

A YAML (or JSON) file with `servers` and `models`; for a model it lists, it overrides the
environment.

```yaml
servers:
  gateway:
    wire: anthropic
    base_url: https://llm-gateway.example.com/anthropic
    api_key_env: GATEWAY_KEY        # the variable holding the key; null sends none
    api_key_header: authorization   # "authorization" sends "Bearer <key>"
    headers: {X-Project: "${PROJECT_ID}"}
models:
  opus-5.5:
    server: gateway
    served_model: claude-opus-5-5
```

- `wire`: `anthropic`, `gemini` or `openai-chat`, matching the model's provider.
- `base_url`, `headers`: `${VAR}` is read from the environment; an unset one is an error.
- `api_key_env`: defaults to the provider's variable above. Never put keys in the file.
- `served_model`: the name sent to the server (default: "Sent as" above).
- `context_tokens`: the window an `openai-chat` model trims its history to.
