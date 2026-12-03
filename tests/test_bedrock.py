import json
import unittest
from unittest.mock import patch

from amp.agents.factory import build_llm
from amp.agents.llm.anthropic import AnthropicClient
from amp.agents.models import profile

try:
    from llm_providers import aws_bedrock
except ImportError:
    aws_bedrock = None

try:
    from amp.agents.llm import bedrock_runtime
except ImportError:
    bedrock_runtime = None


class EventStream:
    def __init__(self, events):
        self.events = events
        self.closed = False

    def __iter__(self):
        return ({"chunk": {"bytes": json.dumps(event).encode()}} for event in self.events)

    def close(self):
        self.closed = True


class BedrockTest(unittest.TestCase):
    def test_direct_anthropic_remains_default(self):
        client = build_llm(profile("opus-5.5"), environ={"ANTHROPIC_API_KEY": "test-key"})
        self.assertIs(type(client), AnthropicClient)
        self.assertEqual(client.url.geturl(), "https://api.anthropic.com/v1/messages")
        self.assertTrue(client.params()["stream"])
        self.assertIn("block_binding", client.params()["thinking"])

    @unittest.skipIf(bedrock_runtime is None, "optional boto3 dependency not installed")
    def test_bundled_sdk_transport_uses_profile_and_native_request(self):
        events = EventStream([{"type": "message_stop"}])
        config = {"AMP_BEDROCK_MODEL_ID": "test-profile", "AMP_BEDROCK_TRANSPORT": "boto3",
                  "AWS_PROFILE": "test-sso", "AWS_REGION": "eu-central-1",
                  "AWS_BEDROCK_GUARDRAIL_ID": "test-guardrail"}
        with patch.dict(bedrock_runtime.os.environ, config, clear=True), \
                patch.object(bedrock_runtime.boto3, "Session") as session:
            sdk = session.return_value.client.return_value
            sdk.invoke_model_with_response_stream.return_value = {"body": events}
            client = build_llm(profile("opus-5.5"))
            client.create(system=[], messages=[], tools=[])
        session.assert_called_once_with(profile_name="test-sso", region_name="eu-central-1")
        request = sdk.invoke_model_with_response_stream.call_args.kwargs
        self.assertEqual(request["modelId"], "test-profile")
        self.assertEqual(request["guardrailIdentifier"], "test-guardrail")
        self.assertEqual(json.loads(request["body"])["anthropic_version"], "bedrock-2023-05-31")
        self.assertTrue(events.closed)

    @unittest.skipIf(bedrock_runtime is None, "optional boto3 dependency not installed")
    def test_bedrock_prices_regional_and_global_cache_usage(self):
        usage = {"input_tokens": 1_000, "output_tokens": 10_000,
                 "cache_creation_input_tokens": 10_000, "cache_read_input_tokens": 10_000}
        cases = {
            "arn:aws:bedrock:eu-central-1:123456789012:inference-profile/eu.anthropic.claude-opus-5-5": 0.2816,
            "global.anthropic.claude-opus-5-5": 0.256,
        }
        for model_id, expected in cases.items():
            with self.subTest(model_id=model_id):
                client = build_llm(profile("opus-5.5"), environ={
                    "AMP_BEDROCK_MODEL_ID": model_id, "AMP_BEDROCK_TRANSPORT": "boto3",
                })
                self.assertAlmostEqual(client.attempt_cost(usage), expected)

    @unittest.skipIf(aws_bedrock is None, "optional Bedrock transport not installed")
    def test_native_multimodal_tool_turn_and_followup(self):
        thinking = {"type": "thinking", "thinking": "move", "signature": "sig"}
        tool = {"type": "tool_use", "id": "tool-1", "name": "action", "input": {}}
        events = EventStream([
            {"type": "message_start", "message": {"id": "msg-1", "usage": {"input_tokens": 15}}},
            {"type": "content_block_start", "index": 0, "content_block": thinking},
            {"type": "content_block_start", "index": 1, "content_block": tool},
            {"type": "content_block_delta", "index": 1,
             "delta": {"type": "input_json_delta", "partial_json": '{"code":"print(1)"}'}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
             "usage": {"output_tokens": 12}},
            {"type": "message_stop"},
        ])
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
        messages = [{"role": "user", "content": [image]}]
        tools = [{"name": "action", "input_schema": {"type": "object"}}]
        env = {"AMP_BEDROCK_MODEL_ID": "test-profile"}
        with patch.object(aws_bedrock, "invoke_anthropic_stream", return_value={
            "body": events, "ResponseMetadata": {"RequestId": "request-1"},
        }) as invoke:
            client = build_llm(profile("opus-5.5", reasoning="low"), environ=env)
            turn = client.create(system=[], messages=messages, tools=tools)
        model_id, body = invoke.call_args.args
        self.assertEqual(model_id, "test-profile")
        self.assertEqual(body["messages"][0]["content"][0]["source"], image["source"])
        self.assertEqual(body["tools"][0]["input_schema"], tools[0]["input_schema"])
        self.assertEqual(body["thinking"], {"type": "adaptive"})
        self.assertEqual(body["output_config"], {"effort": "low"})
        self.assertNotIn("stream", body)
        self.assertTrue(events.closed)
        self.assertEqual(turn.stop_reason, "tool_use")
        self.assertEqual(turn.request_id, "request-1")
        self.assertEqual(turn.usage, {"input_tokens": 15, "output_tokens": 12})
        tool_result = {"type": "tool_result", "tool_use_id": "tool-1", "content": "ok"}
        followup = client.build(system=[], tools=tools, messages=[
            *messages, {"role": "assistant", "content": turn.content},
            {"role": "user", "content": [tool_result]},
        ])
        history = followup["messages"]
        self.assertEqual(history[1]["content"], [thinking, {**tool, "input": {"code": "print(1)"}}])
        self.assertEqual(history[2]["content"][0]["tool_use_id"], "tool-1")

    @unittest.skipIf(aws_bedrock is None, "optional Bedrock transport not installed")
    def test_truncated_stream_retries_and_accounts_for_partial_usage(self):
        begin = {"type": "message_start", "message": {"usage": {"input_tokens": 15}}}
        partial = EventStream([begin])
        complete = EventStream([begin, {"type": "message_stop"}])
        with patch.object(aws_bedrock, "invoke_anthropic_stream", side_effect=[
            {"body": partial}, {"body": complete},
        ]):
            client = build_llm(profile("opus-5.5"), environ={"AMP_BEDROCK_MODEL_ID": "test-profile"})
            with patch.object(client, "sleep"):
                turn = client.create(system=[], messages=[], tools=[])
        self.assertTrue(partial.closed and complete.closed)
        self.assertEqual(turn.attempts, 2)
        self.assertEqual(turn.errors[0]["usage"], {"input_tokens": 15})
