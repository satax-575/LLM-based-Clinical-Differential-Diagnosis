"""
api/auth.py

API Key authentication middleware for FastAPI inference server.
Enforces X-API-Key header validation while bypassing public endpoints.
"""

import os
from typing import Optional, Set
from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response, JSONResponse

from src.utils.logger import get_logger

log = get_logger("api.auth")

PUBLIC_ENDPOINTS: Set[str] = {
    "/",
    "/health",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/favicon.ico",
}


class APIKeyMiddleware(BaseHTTPMiddleware):
    """
    Middleware that checks for a valid X-API-Key header on protected routes.

    If API_KEY environment variable is not set or empty, authentication
    is disabled (development mode).

    Parameters
    ----------
    app : FastAPI
        The FastAPI application.
    api_key : Optional[str]
        The expected secret API key. Defaults to API_KEY env var.
    header_name : str
        The header name to inspect. Defaults to "X-API-Key".
    """

    def __init__(
        self,
        app,
        api_key: Optional[str] = None,
        header_name: str = "X-API-Key",
    ):
        super().__init__(app)
        self.api_key = api_key or os.environ.get("API_KEY", "").strip()
        self.header_name = header_name

        if self.api_key:
            log.info(f"API Key Authentication ENABLED (Header: {header_name})")
        else:
            log.warning("API Key Authentication DISABLED (API_KEY env var not set — dev mode)")

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        # If auth disabled or route is public, bypass check
        if not self.api_key or request.url.path in PUBLIC_ENDPOINTS or request.url.path.startswith("/docs"):
            return await call_next(request)

        # Allow OPTIONS request for CORS preflight
        if request.method == "OPTIONS":
            return await call_next(request)

        provided_key = request.headers.get(self.header_name)
        if not provided_key or provided_key != self.api_key:
            log.warning(
                f"Unauthorized access attempt | path={request.url.path} | "
                f"client={request.client.host if request.client else 'unknown'}"
            )
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "detail": "Invalid or missing API key. Provide valid 'X-API-Key' header.",
                    "status_code": 401,
                },
                headers={"WWW-Authenticate": "ApiKey"},
            )

        return await call_next(request)
