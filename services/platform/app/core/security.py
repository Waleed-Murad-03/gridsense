import hmac
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import TOKEN_MINUTES, demo_password, jwt_secret

ROLES = ("operator", "engineer", "planner", "admin")

# Demo users: username -> role. The password is DEMO_PASSWORD from .env.
USERS = {
    "operator1": "operator",
    "engineer1": "engineer",
    "planner1": "planner",
    "admin1": "admin",
}

bearer = HTTPBearer(auto_error=False)


def _secret() -> str:
    secret = jwt_secret()
    if len(secret) < 32:
        # Refuse to sign or check tokens with a weak or missing secret.
        raise HTTPException(503, "JWT_SECRET is missing or shorter than 32 characters")
    return secret


def check_password(username: str, password: str) -> str | None:
    """Return the user's role if the login is right, otherwise None."""
    role = USERS.get(username)
    expected = demo_password()
    if role is None or not expected:
        return None
    # compare_digest takes the same time for every guess (no timing hints).
    if not hmac.compare_digest(password.encode(), expected.encode()):
        return None
    return role


def create_token(username: str, role: str) -> tuple[str, datetime]:
    expires = datetime.now(timezone.utc) + timedelta(minutes=TOKEN_MINUTES)
    claims = {"sub": username, "role": role, "exp": expires}
    return jwt.encode(claims, _secret(), algorithm="HS256"), expires


def current_user(
    token: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> dict:
    """Read the Bearer token. 401 if it is missing, wrong or expired."""
    if token is None:
        raise HTTPException(401, "missing token: send Authorization: Bearer <token>")
    try:
        claims = jwt.decode(
            token.credentials,
            _secret(),
            algorithms=["HS256"],
            options={"require": ["sub", "role", "exp"]},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "token expired") from None
    except jwt.InvalidTokenError:
        raise HTTPException(401, "invalid token") from None
    if claims["role"] not in ROLES:
        raise HTTPException(401, "invalid token")
    return {"username": claims["sub"], "role": claims["role"]}


def require_role(*allowed: str):
    """Dependency: 403 if the logged-in user's role is not allowed."""

    def check(user: dict = Depends(current_user)) -> dict:
        if user["role"] not in allowed:
            raise HTTPException(403, f"role '{user['role']}' may not use this route")
        return user

    return check
