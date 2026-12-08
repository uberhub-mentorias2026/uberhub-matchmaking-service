"""Autenticação por JWT HS256 com segredo compartilhado (CR-13).

Mesmas regras do Mentorship (SecurityConfig + JwtRolesConverter): o claim de roles
pode se chamar "roles" ou "role", vir como lista ou texto ("ROLE_MENTEE,ROLE_MENTOR"),
em qualquer caixa, com ou sem o prefixo ROLE_.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app import config
from app.errors import ApiError

_bearer = HTTPBearer(auto_error=False, description="JWT HS256 do auth-service")
_WWW = {"WWW-Authenticate": "Bearer"}


@dataclass
class Principal:
    subject: str | None
    user_id: str | None
    roles: set[str] = field(default_factory=set)
    claims: dict[str, Any] = field(default_factory=dict)


def extract_roles(claims: dict[str, Any], claim_names: list[str] | None = None) -> set[str]:
    raw = None
    for name in claim_names or config.JWT_ROLES_CLAIM:
        if claims.get(name) is not None:
            raw = claims[name]
            break
    if isinstance(raw, (list, tuple, set)):
        values = [str(v) for v in raw]
    elif isinstance(raw, str):
        values = re.split(r"[\s,]+", raw)
    else:
        values = []
    roles = set()
    for value in values:
        role = value.strip().upper()
        if role:
            roles.add(role if role.startswith("ROLE_") else f"ROLE_{role}")
    return roles


def decode_token(token: str) -> Principal:
    try:
        claims = jwt.decode(
            token,
            config.JWT_SECRET,
            algorithms=config.JWT_ALGORITHMS,
            leeway=config.JWT_LEEWAY_SECONDS,
            options={"require": [], "verify_aud": False},
        )
    except jwt.ExpiredSignatureError:
        raise ApiError(401, "unauthorized", "Token expirado", _WWW)
    except jwt.PyJWTError:
        raise ApiError(401, "unauthorized", "Token inválido", _WWW)
    return Principal(
        subject=claims.get("sub"),
        user_id=str(claims["userId"]) if claims.get("userId") is not None else None,
        roles=extract_roles(claims),
        claims=claims,
    )


def require_roles(allowed: set[str]) -> Callable[..., Principal]:
    """Dependência: token válido e, se `allowed` não estiver vazio, uma das roles."""

    def _dependency(
        credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    ) -> Principal:
        if credentials is None or not credentials.credentials:
            raise ApiError(401, "unauthorized", "Token ausente", _WWW)
        principal = decode_token(credentials.credentials)
        if allowed and not (principal.roles & allowed):
            raise ApiError(403, "forbidden", "Perfil sem permissão para este recurso")
        return principal

    return _dependency
