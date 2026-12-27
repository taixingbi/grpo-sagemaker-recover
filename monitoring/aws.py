"""AWS client factory and error capture. Every failed call keeps its error code and request ID."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

HOLD = Path(__file__).resolve().parents[1] / "configs/aws_hold.txt"

# Bounded retries: botocore "standard" mode retries only throttling, 5xx and connection errors.
CONFIG = Config(retries={"mode": "standard", "max_attempts": 5}, connect_timeout=10, read_timeout=60)
TRANSIENT = {"ThrottlingException", "Throttling", "TooManyRequestsException", "RequestLimitExceeded", "SlowDown",
             "ServiceUnavailable", "InternalFailure", "InternalServerError", "InternalError", "RequestTimeout", "RequestTimeoutException"}


def redact(text: str) -> str:
    """Hide 12-digit account IDs, so records can be shared."""
    return re.sub(r"(?<!\d)\d{12}(?!\d)", "<account>", text)


class AwsCallError(RuntimeError):
    """A failed AWS call in a form suitable for later diagnosis research."""

    def __init__(self, operation: str, code: str, message: str, *, request_id=None, http_status=None, retries=0):
        super().__init__(f"{operation}: {code}: {message}" + (f" (request {request_id})" if request_id else ""))
        self.operation, self.code, self.message = operation, code, message
        self.request_id, self.http_status, self.retries = request_id, http_status, retries
        self.time = time.time()

    @property
    def transient(self) -> bool:
        return self.code in TRANSIENT or (self.http_status or 0) >= 500 or self.http_status is None

    def to_dict(self) -> dict:
        return {"operation": self.operation, "code": self.code, "message": redact(self.message), "request_id": self.request_id,
                "http_status": self.http_status, "retries": self.retries, "transient": self.transient, "time": self.time}


def require_role() -> None:
    """Accept only the operator session that our two scripts set up; refuse every other source of credentials.

    A session token alone proves nothing: single sign-on and instance roles have one too. Without this check, a failed
    role assumption can fall through to the `default` profile.
    """
    if HOLD.exists():
        raise RuntimeError("refused: AWS is on hold, see configs/aws_hold.txt")
    s = boto3.Session()
    c = s.get_credentials()
    by_env = c is not None and c.method == "env" and c.token and c.access_key == os.environ.get("SM_OPERATOR_SESSION")
    by_profile = c is not None and c.method.startswith("assume-role") and s.profile_name == "sm-operator"
    if not (by_env or by_profile):
        raise RuntimeError("refused: no operator role session. Run `source scripts/env.sh` and check that it succeeded")


def client(service: str, region: str):
    require_role()
    return boto3.client(service, region_name=region, config=CONFIG)


def call(aws_client, operation: str, **kwargs) -> dict:
    """Invoke `operation`, converting any failure to AwsCallError."""
    try:
        return getattr(aws_client, operation)(**kwargs)
    except ClientError as e:
        meta, err = e.response.get("ResponseMetadata", {}), e.response.get("Error", {})
        raise AwsCallError(operation, err.get("Code", "Unknown"), err.get("Message", ""), request_id=meta.get("RequestId"),
                           http_status=meta.get("HTTPStatusCode"), retries=meta.get("RetryAttempts", 0)) from e
    except BotoCoreError as e:  # no response: network, credentials or parameter validation
        status = 400 if type(e).__name__ in {"ParamValidationError", "NoCredentialsError", "PartialCredentialsError"} else None
        raise AwsCallError(operation, type(e).__name__, str(e), http_status=status) from e


def pages(aws_client, operation: str, key: str, **kwargs):
    """Yield items under `key` from a NextToken-style API."""
    while True:
        r = call(aws_client, operation, **kwargs)
        yield from r.get(key, [])
        if not r.get("NextToken"):
            return
        kwargs["NextToken"] = r["NextToken"]
