from fastapi import APIRouter, Depends, HTTPException

from app.core.config import TOKEN_MINUTES
from app.core.security import check_password, create_token, current_user
from app.schemas.auth import LoginIn, MeOut, TokenOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn) -> TokenOut:
    role = check_password(body.username, body.password)
    if role is None:
        # Same message for wrong user and wrong password: no hints for guessers.
        raise HTTPException(401, "wrong username or password")
    token, expires = create_token(body.username, role)
    return TokenOut(
        access_token=token,
        expires_in=TOKEN_MINUTES * 60,
        expires_at=expires,
        role=role,
    )


@router.get("/me", response_model=MeOut)
def me(user: dict = Depends(current_user)) -> MeOut:
    return MeOut(**user)
