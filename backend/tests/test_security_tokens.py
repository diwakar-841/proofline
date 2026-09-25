import base64
import hashlib
import hmac

from app.core import security


def test_malformed_signed_token_returns_none_instead_of_raising():
    """A correctly signed but malformed payload is still untrusted input."""
    payload_b64 = base64.urlsafe_b64encode(b"user:session:not-a-timestamp").decode().rstrip("=")
    signature = hmac.new(
        security._secret_key(),
        payload_b64.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    assert security.verify_signed_token(f"{payload_b64}.{signature}", "session") is None


def test_invalid_base64_signed_token_returns_none_instead_of_raising():
    payload_b64 = "not-valid-base64"
    signature = hmac.new(
        security._secret_key(),
        payload_b64.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    assert security.verify_signed_token(f"{payload_b64}.{signature}", "session") is None