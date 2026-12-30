"""
api/auth.py

API Key authentication middleware for the FastAPI inference server.
- Constant-time comparison via hmac.compare_digest (prevents timing attacks)
- Bypasses public health/docs endpoints (and metrics only when METRICS_PUBLIC=true)
- Fails fast in production via Settings.validate_for_startup()
"""

from __future__ import annotations

import hmac
import os
from typing import Optional, Set

from fastapi import Request, status
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

from src.utils.logger import get_logger

log = get_logger("api.auth")

PUBLIC_ENDPOINTS: Set[str] = {
    "/",
    "/health",
    "/health/live",
    "/health/ready",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/favicon.ico",
}

METRICS_ENDPOINTS: Set[str] = {
    "/metrics",
    "/metrics/prometheus",
}


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Middleware enforcing X-API-Key header on protected routes."""

    def __init__(
        self,
        app,
        api_key: Optional[str] = None,
        header_name: str = "X-API-Key",
        metrics_public: Optional[bool] = None,
    ):
        super().__init__(app)
        self.api_key = (api_key if api_key is not None else os.environ.get("API_KEY", "")).strip()
        self.header_name = header_name
        if metrics_public is None:
            metrics_public = os.environ.get("METRICS_PUBLIC", "false").lower() == "true"
        self.metrics_public = metrics_public

        if self.api_key:
            log.info(
                f"API Key Authentication ENABLED (header={header_name}, metrics_public={metrics_public})"
            )
        else:
            log.warning("API Key Authentication DISABLED (API_KEY not set — dev mode only)")

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        path = request.url.path
        if (
            not self.api_key
            or path in PUBLIC_ENDPOINTS
            or path.startswith("/docs")
            or (self.metrics_public and path in METRICS_ENDPOINTS)
            or request.method == "OPTIONS"
        ):
            return await call_next(request)

        provided_key = request.headers.get(self.header_name, "")
        if not provided_key or not hmac.compare_digest(provided_key, self.api_key):
            log.warning(
                f"Unauthorized access attempt | path={path} | "
                f"client={request.client.host if request.client else 'unknown'}"
            )
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "detail": "Invalid or missing API key. Provide a valid 'X-API-Key' header.",
                    "status_code": 401,
                },
                headers={"WWW-Authenticate": "ApiKey"},
            )

        return await call_next(request)
