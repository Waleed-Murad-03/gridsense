from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["operator", "engineer", "planner", "admin"]


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=200)


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    expires_at: datetime
    role: Role


class MeOut(BaseModel):
    username: str
    role: Role
