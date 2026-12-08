"""Erros no formato do Mentorship: {status, error, message, path, timestamp}."""
import logging
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("matchmaking.errors")

_HTTP_ERROR_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    415: "unsupported_media_type",
    500: "internal_error",
    503: "service_unavailable",
}


class ApiError(Exception):
    """Erro de negócio com código estável em `error` (ex.: no_eligible_mentor)."""

    def __init__(self, status: int, error: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.error = error
        self.message = message
        self.headers = headers or {}


def _timestamp() -> str:
    # Mesmo formato do LocalDateTime serializado pelo Spring (sem fuso), em UTC.
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="milliseconds")


def error_response(
    request: Request, status: int, error: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = {
        "status": status,
        "error": error,
        "message": message,
        "path": request.url.path,
        "timestamp": _timestamp(),
    }
    return JSONResponse(status_code=status, content=body, headers=headers)


def _format_validation(exc: RequestValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", []) if p != "body"]
        parts.append(f"{'.'.join(loc) or 'body'}: {err.get('msg', 'inválido')}")
    return "; ".join(parts) or "Corpo da requisição inválido"


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return error_response(request, exc.status, exc.error, exc.message, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # 400, como o MethodArgumentNotValidException do Mentorship (FastAPI usaria 422).
        return error_response(request, 400, "validation_error", _format_validation(exc))

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        code = _HTTP_ERROR_CODES.get(exc.status_code, "error")
        message = exc.detail if isinstance(exc.detail, str) else code
        return error_response(request, exc.status_code, code, message, getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        logger.exception("Erro inesperado em %s", request.url.path)
        return error_response(request, 500, "internal_error", "Erro interno no matchmaking-service")
