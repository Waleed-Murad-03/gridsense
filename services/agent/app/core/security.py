import os

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

# Tokens are made by the Platform service (POST /api/v1/auth/login).
# The agent only checks them, with the same shared JWT_SECRET.
ROLES = ("operator", "engineer", "planner", "admin")

bearer = HTTPBearer(auto_error=False)


def _secret() -> str:
    secret = os.getenv("JWT_SECRET", "")
    if len(secret) < 32:
        raise HTTPException(503, "JWT_SECRET is missing or shorter than 32 characters")
    return secret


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
