"""Build AWS Bedrock clients from .env settings (no terminal exports needed)."""
import boto3
from botocore.config import Config as BotoConfig

from app.config import settings

# Values shipped in the sample .env that mean "not configured yet". A placeholder
# AWS_SESSION_TOKEN is especially harmful: it makes AWS reject a real access key
# with "The security token included in the request is invalid".
_PLACEHOLDERS = {"", "your-access-key", "your-secret-key", "optional-session-token"}


def clean_credential(value: str | None) -> str | None:
    """Return ``Nonee`` for empty or sample/placeholder credential values."""
    if not value or value in _PLACEHOLDERS:
        return None
    return value


def credentials_configured() -> bool:
    """True when real-looking AWS credentials are present in settings."""
    return bool(
        clean_credential(settings.aws_access_key_id)
        and clean_credential(settings.aws_secret_access_key)
    )


def _client(service: str):
    return boto3.client(
        service,
        region_name=settings.aws_region,
        aws_access_key_id=clean_credential(settings.aws_access_key_id),
        aws_secret_access_key=clean_credential(settings.aws_secret_access_key),
        aws_session_token=clean_credential(settings.aws_session_token),
        config=BotoConfig(retries={"max_attempts": 3, "mode": "standard"}),
    )


def bedrock_runtime_client():
    """Data-plane client used to invoke models (Converse/InvokeModel)."""
    return _client("bedrock-runtime")


def bedrock_control_client():
    """Control-plane client (ListFoundationModels, GetInferenceProfile, ...).

    langchain-aws builds this alongside the runtime client; supplying it
    explicitly keeps every AWS call on the .env credentials instead of falling
    back to the machine's default profile chain.
    """
    return _client("bedrock")
