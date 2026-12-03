#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Bedrock transport for AMP's native Claude Messages conversation."""

from __future__ import annotations

import json
import time
from contextlib import closing

from amp.agents.credentials import BEDROCK_TRANSPORT_ENV
from amp.agents.llm.anthropic import AnthropicClient, Stream
from amp.agents.llm.base import LLMError, Retry, Turn, budget_exhausted

ERROR_STATUS = {
    "throttlingexception": 429,
    "serviceunavailableexception": 503,
    "internalserverexception": 500,
    "modelstreamerrorexception": 502,
    "modeltimeoutexception": 408,
    "validationexception": 400,
}
OPUS_55_GLOBAL_PRICE = {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write": 5.0}
OPUS_55_REGIONAL_PRICE = {"input": 4.4, "output": 22.0, "cache_read": 0.22, "cache_write": 5.5}


def opus_price_per_mtok(model_id: str) -> dict:
    """AWS Standard rates with five-minute prompt caching; ARNs end in the profile ID."""
    profile_id = model_id.rsplit("/", 1)[-1]
    return OPUS_55_GLOBAL_PRICE if profile_id.startswith("global.") else OPUS_55_REGIONAL_PRICE


class BedrockClient(AnthropicClient):
    computed_source = "bedrock_estimate"

    def __init__(self, effort: str, *, model: str, transport: str,
                 price: dict | None = None, **kw):
        if transport == "llm_providers":
            try:
                from llm_providers.aws_bedrock import invoke_anthropic_stream
            except ImportError as e:
                raise LLMError("Bedrock requires updated llm_providers on PYTHONPATH and its "
                               "Bedrock dependencies (boto3, python-dotenv)") from e
        elif transport == "boto3":
            try:
                from amp.agents.llm.bedrock_runtime import invoke_anthropic_stream
            except ImportError as e:
                raise LLMError("The bundled Bedrock transport requires boto3") from e
        else:
            raise LLMError(f"{BEDROCK_TRANSPORT_ENV} must be llm_providers or boto3")
        super().__init__(effort, model=model, price=price, **kw)
        self.invoke = invoke_anthropic_stream

    def params(self) -> dict:
        # Anthropic's direct-API thinking-binding beta is not part of this transport.
        return {"max_tokens": self.max_tokens, "thinking": {"type": "adaptive"},
                "output_config": {"effort": self.effort}}

    def once(self, payload: bytes, body: dict, force_token: bool, attempt: int) -> Turn:
        from botocore.exceptions import (
            BotoCoreError,
            ClientError,
            ConnectionError,
            ConnectTimeoutError,
            HTTPClientError,
            ReadTimeoutError,
        )

        left = self.remaining()
        timeout = self.read_timeout_s if left is None else max(0.001, min(self.read_timeout_s, left))
        self._cut = timeout < self.read_timeout_s
        start = time.monotonic()
        st = Stream()
        raw = bytearray()
        ttft = None
        rid, headers = "", {}
        try:
            response = self.invoke(self.model, body, timeout=timeout)
            metadata = response.get("ResponseMetadata") or {}
            rid = metadata.get("RequestId", "")
            headers = metadata.get("HTTPHeaders") or {}
            with closing(response["body"]) as events:
                for event in events:
                    self.check()
                    chunk = event.get("chunk")
                    if chunk is None:
                        code, error = next(iter(event.items()))
                        raise self.bedrock_error(code, error.get("message", ""), None, rid, headers)
                    if ttft is None:
                        ttft = time.monotonic() - start
                    data = json.loads(chunk["bytes"])
                    raw.extend(b"data: " + json.dumps(data).encode() + b"\n\n")
                    st.feed("", data)
                    if st.done:
                        break
                if not st.done:
                    raise Retry("Bedrock stream ended before message_stop")
        except ClientError as e:
            meta, err = e.response.get("ResponseMetadata", {}), e.response.get("Error", {})
            failure = self.bedrock_error(err.get("Code", ""), err.get("Message", ""),
                                         meta.get("HTTPStatusCode"), meta.get("RequestId", rid),
                                         meta.get("HTTPHeaders", headers))
            if isinstance(failure, Retry):
                failure.usage = st.usage
            raise failure from None
        except (ConnectTimeoutError, ReadTimeoutError) as e:
            raise Retry(f"Bedrock: {type(e).__name__}", usage=st.usage, timeout=True) from None
        except (ConnectionError, HTTPClientError, OSError, UnicodeError, json.JSONDecodeError) as e:
            raise Retry(f"Bedrock: {type(e).__name__}", usage=st.usage) from None
        except BotoCoreError as e:
            raise LLMError(f"Bedrock: {type(e).__name__}; check AWS credentials and region") from None
        except Retry as e:
            e.usage = e.usage or st.usage
            raise

        turn = self.stream_turn(st, headers, rid)
        turn.raw, turn.ttft_s = bytes(raw), ttft
        return turn

    def bedrock_error(self, code, message, status, rid, headers):
        status = ERROR_STATUS.get(code.lower(), status or 500)
        msg = f"Bedrock {code} request {rid}: {message[:400]}"
        return budget_exhausted(status, message, msg) or self.http_error(status, message, msg, headers)
