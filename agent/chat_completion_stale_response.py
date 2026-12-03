"""Recognize provider responses without confusing transport failures with reachability."""


def is_responsive_provider_error(error) -> bool:
    """HTTP status errors prove reachability; timeout/socket errors do not.

    OpenAI/Anthropic expose status_code, httpx exposes response.status_code,
    and botocore exposes response.ResponseMetadata.HTTPStatusCode.
    """
    response = getattr(error, "response", None)
    metadata = response.get("ResponseMetadata") if isinstance(response, dict) else None
    candidates = (
        getattr(error, "status_code", None),
        getattr(response, "status_code", None),
        metadata.get("HTTPStatusCode") if isinstance(metadata, dict) else None,
    )
    return any(isinstance(status, int) and not isinstance(status, bool) and 100 <= status < 600
               for status in candidates)
