"""Bearer-token check shared with the forecast service (roles per route).

The Platform squad's login (POST /api/v1/auth/login) is not built yet, so this is a small
LOCAL check that follows the same convention. Everything token-related lives in this file;
when the Platform squad's tokens are ready, only this file changes (for example to PyJWT
or to their public key), never the routes.

Token format the Platform squad must issue (until agreed otherwise):
    header   {"alg": "HS256", "typ": "JWT"}
    payload  {"sub": "<username>", "role": "operator|engineer|planner|admin", "exp": <unix seconds>}
    signed   HMAC-SHA256 with the shared secret ANOMALY_JWT_SECRET
    sent as  Authorization: Bearer <token>

Built with Python's standard library only (hmac, hashlib, base64, json): no extra package.
Only HS256 is accepted ("alg": "none" and every other algorithm are refused).

Make a local test token (from services/anomaly, venv active; uses ANOMALY_JWT_SECRET):
    python -m app.core.auth --role operator --minutes 60      (reads .env like uvicorn --env-file)
"""
import argparse
import base64
import binascii
import hashlib
import hmac
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.errors import APIError

ROLES = ("operator", "engineer", "planner", "admin")
ALGORITHM = "HS256"
_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="bearer",
    description="JWT from the Platform login (HS256, claims sub, role, exp)",
)


@dataclass(frozen=True)
class User:
    username: str
    role: str


class TokenError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    if not text or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for c in text):
        raise ValueError("not base64url")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(signing_input: bytes, secret: str) -> bytes:
    return hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()


def create_token(username: str, role: str, secret: str, minutes: float = 60, now: float | None = None) -> str:
    """A signed token (for local testing; in production the Platform service issues tokens)."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    now = time.time() if now is None else now
    header = _b64url_encode(json.dumps({"alg": ALGORITHM, "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url_encode(json.dumps({"sub": username, "role": role, "iat": int(now),
                                         "exp": int(now + minutes * 60)}, separators=(",", ":")).encode())
    signature = _b64url_encode(_sign(f"{header}.{payload}".encode("ascii"), secret))
    return f"{header}.{payload}.{signature}"


def verify_token(token: str, secret: str, now: float | None = None) -> User:
    """Check signature, algorithm, expiry and claims. Raises TokenError on any problem."""
    parts = token.split(".")
    if len(parts) != 3:
        raise TokenError("invalid_token", "token is not a JWT (expected header.payload.signature)")
    try:
        header = json.loads(_b64url_decode(parts[0]))
        payload = json.loads(_b64url_decode(parts[1]))
        signature = _b64url_decode(parts[2])
    except (ValueError, binascii.Error, UnicodeDecodeError):
        raise TokenError("invalid_token", "token could not be decoded") from None
    if not isinstance(header, dict) or header.get("alg") != ALGORITHM:
        raise TokenError("invalid_token", f"token algorithm must be {ALGORITHM}")
    expected = _sign(f"{parts[0]}.{parts[1]}".encode("ascii"), secret)
    if not hmac.compare_digest(signature, expected):
        raise TokenError("invalid_token", "token signature is not valid")
    if not isinstance(payload, dict):
        raise TokenError("invalid_token", "token payload is not an object")
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        raise TokenError("invalid_token", "token has no expiry (exp)")
    now = time.time() if now is None else now
    if now >= exp:
        raise TokenError("token_expired", "token has expired")
    nbf = payload.get("nbf")
    if isinstance(nbf, (int, float)) and now < nbf:
        raise TokenError("invalid_token", "token is not valid yet")
    sub, role = payload.get("sub"), payload.get("role")
    if not isinstance(sub, str) or not sub:
        raise TokenError("invalid_token", "token has no user (sub)")
    if role not in ROLES:
        raise TokenError("invalid_token", f"token role must be one of {', '.join(ROLES)}")
    return User(username=sub, role=role)


def _unauthorized(code: str, message: str) -> APIError:
    return APIError(401, code, message, headers={"WWW-Authenticate": "Bearer"})


def current_user(request: Request,
                 credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> User:
    """Any valid token (any role)."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("missing_token", "send a token: Authorization: Bearer <token>")
    try:
        return verify_token(credentials.credentials, request.app.state.settings.jwt_secret)
    except TokenError as e:
        raise _unauthorized(e.code, e.message) from None


def require_roles(*roles: str):
    """Dependency: a valid token whose role is one of `roles` (else 401 / 403)."""
    unknown = set(roles) - set(ROLES)
    if unknown:
        raise ValueError(f"unknown roles {unknown}")

    def check(user: User = Depends(current_user)) -> User:
        if user.role not in roles:
            raise APIError(403, "forbidden", f"role '{user.role}' may not use this route; allowed: {', '.join(roles)}")
        return user

    return check


if __name__ == "__main__":
    from app.core.settings import Settings
    p = argparse.ArgumentParser(description="Print a local test token signed with ANOMALY_JWT_SECRET.")
    p.add_argument("--role", default="operator", choices=ROLES)
    p.add_argument("--user", default="demo")
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--env-file", default=".env", help="read FORECAST_JWT_SECRET from this file if it exists")
    a = p.parse_args()
    if a.env_file and Path(a.env_file).exists():
        from dotenv import load_dotenv
        load_dotenv(a.env_file)      # same file uvicorn reads with --env-file
    settings = Settings.from_env()
    if settings.uses_dev_secret:
        print("note: signed with the development secret (local use only)", file=sys.stderr)
    print(create_token(a.user, a.role, settings.jwt_secret, a.minutes))
