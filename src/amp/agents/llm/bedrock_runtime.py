#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Optional standalone AWS SDK transport; does not import llm_providers."""

import json
import os

import boto3
from botocore.config import Config


def invoke_anthropic_stream(model_id: str, body: dict, *, timeout: float):
    session = boto3.Session(profile_name=os.environ.get("AWS_PROFILE"),
                            region_name=os.environ.get("AWS_REGION", "eu-central-1"))
    cfg = Config(connect_timeout=min(timeout, int(os.environ.get("AWS_BEDROCK_CONNECT_TIMEOUT", "60"))),
                 read_timeout=min(timeout, int(os.environ.get("AWS_BEDROCK_READ_TIMEOUT", "3600"))),
                 retries={"total_max_attempts": 1})
    client = session.client("bedrock-runtime", config=cfg)
    options = {}
    if identifier := os.environ.get("AWS_BEDROCK_GUARDRAIL_ID"):
        options = {"guardrailIdentifier": identifier,
                   "guardrailVersion": os.environ.get("AWS_BEDROCK_GUARDRAIL_VERSION", "DRAFT")}
    return client.invoke_model_with_response_stream(
        modelId=model_id, contentType="application/json", accept="application/json",
        body=json.dumps({**body, "anthropic_version": "bedrock-2023-05-31"}), **options)
