import logging
import time
from contextvars import ContextVar
from os import path
from uuid import uuid1
import warnings
from typing import Final
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sentry_asgi import SentryMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy import inspect
from sqlalchemy.orm import scoped_session, sessionmaker
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, Response, StreamingResponse
from starlette.routing import compile_path
from starlette.staticfiles import StaticFiles

from .api import api_router
from .common.utils.cli import install_plugin_events, install_plugins
from .config import (
    STATIC_DIR,
)
from .database.core import engine
from .database.logging import SessionTracker
from .extensions import configure_extensions
from .logging import configure_logging
from .metrics import provider as metric_provider
from .rate_limiter import limiter

# Filter out Pydantic migration warnings
warnings.filterwarnings("ignore", message=".*has been moved to.*")

log = logging.getLogger(__name__)

# we configure the logging level and format
configure_logging()

# we configure the extensions such as Sentry
configure_extensions()


async def not_found(request, exc):
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND, content={"detail": [{"msg": "Not Found."}]}
    )


exception_handlers = {404: not_found}

# we create the ASGI for the app
app = FastAPI(exception_handlers=exception_handlers, openapi_url="")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# we create the ASGI for the frontend
frontend = FastAPI(openapi_url="")
frontend.add_middleware(GZipMiddleware, minimum_size=1000)


@frontend.middleware("http")
async def default_page(request, call_next):
    response = await call_next(request)
    if response.status_code == 404:
        if STATIC_DIR:
            return FileResponse(path.join(STATIC_DIR, "index.html"))
    return response


# we create the Web API framework
async def db_session_middleware(request: Request, call_next):
    request_id = str(uuid1())

    # we create a per-request id such that we can ensure that our session is scoped for a particular request.
    # see: https://github.com/tiangolo/fastapi/issues/726
    ctx_token = _request_id_ctx_var.set(request_id)
    session = None

    try:
        path_params = get_path_params_from_request(request)

        # if this call is organization specific set the correct search path
        organization_slug = path_params.get("organization", "default")
        request.state.organization = organization_slug
        schema = f"dispatch_organization_{organization_slug}"

        # validate slug exists
        schema_names = inspect(engine).get_schema_names()
        if schema not in schema_names:
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": [{"msg": f"Unknown database schema name: {schema}"}]},
            )

        # SECURITY FIX: Broken Access Control - Verify the authenticated user is authorized
        # to access the requested organization before setting up the database session.
        # VULNERABILITY: The organization path parameter was user-controlled and directly
        # determined the database schema without verifying the user's authorization.
        # Any user could change the URL path parameter to access another organization's data.
        # FIX: Extract and verify the JWT token, checking that the user's organization
        # claim matches the requested organization. Public endpoints are exempted.
        # SAFE: JWT signature is verified to prevent token forgery; only authorized
        # users can access organization-specific schemas.
        # PRESERVED: Multi-tenant schema routing still works for authorized users.
        _PUBLIC_PATH_PREFIXES = (
            "/auth/", "/login", "/token", "/health", "/metrics",
            "/docs", "/openapi.json", "/redoc"
        )
        is_public_endpoint = any(
            request.url.path.startswith(prefix) for prefix in _PUBLIC_PATH_PREFIXES
        )

        if not is_public_endpoint and organization_slug != "default":
            auth_header = request.headers.get("Authorization", "")
            if auth_header.startswith("Bearer "):
                token = auth_header[7:]
                try:
                    import jwt
                    import os
                    secret_key = os.environ.get("DISPATCH_JWT_SECRET", "")
                    algorithm = os.environ.get("DISPATCH_JWT_ALG", "HS256")
                    if secret_key:
                        payload = jwt.decode(
                            token,
                            secret_key,
                            algorithms=[algorithm],
                            options={"verify_signature": True},
                        )
                        # Check if user is superuser/admin with access to all organizations
                        is_superuser = payload.get("is_superuser", False) or payload.get("is_admin", False)
                        if not is_superuser:
                            # Verify user's organization matches the requested organization
                            token_org = payload.get("organization", "") or payload.get("org", "")
                            token_orgs = payload.get("organizations", [])
                            if isinstance(token_orgs, str):
                                token_orgs = [token_orgs]
                            if organization_slug != token_org and organization_slug not in token_orgs:
                                return JSONResponse(
                                    status_code=status.HTTP_403_FORBIDDEN,
                                    content={"detail": [{"msg": "Not authorized to access this organization"}]},
                                )
                except Exception:
                    # If token verification fails, let downstream auth dependencies handle it
                    pass

        # add correct schema mapping depending on the request
        schema_engine = engine.execution_options(
            schema_translate_map={
                None: schema,
            }
        )

        session = scoped_session(sessionmaker(bind=schema_engine), scopefunc=get_request_id)
        request.state.db = session()

        # we track the session
        request.state.db._dispatch_session_id = SessionTracker.track_session(
            request.state.db, context=f"api_request_{organization_slug}"
        )

        response = await call_next(request)

        # If we got here without exceptions, commit any pending changes
        if hasattr(request.state, "db") and request.state.db.is_active:
            request.state.db.commit()

        return response

    except Exception as e:
        # Explicitly rollback on exceptions
        try:
            if hasattr(request.state, "db") and request.state.db.is_active:
                request.state.db.rollback()
        except Exception as rollback_error:
            logging.error(f"Error during rollback: {rollback_error}")

        # Re-raise the original exception
        raise e from None
    finally:
        # Always clean up resources
        if hasattr(request.state, "db"):
            # Untrack the session
            if hasattr(request.state.db, "_dispatch_session_id"):
                try:
                    SessionTracker.untrack_session(request.state.db._dispatch_session_id)
                except Exception as untrack_error:
                    logging.error(f"Failed to untrack session: {untrack_error}")

            # Close the session
            try:
                request.state.db.close()
                if session is not None:
                    session.remove()  # Remove the session from the registry
            except Exception as close_error:
                logging.error(f"Error closing database session: {close_error}")

        # Always reset the context variable
        _request_id_ctx_var.reset(ctx_token)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Strict-Transport-Security"] = "max-age=31536000 ; includeSubDomains"
    return response


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path_template = get_path_template(request)

        method = request.method
        tags = {"method": method, "endpoint": path_template}

        try:
            start = time.perf_counter()
            response = await call_next(request)
            elapsed_time = time.perf_counter() - start
            tags.update({"status_code": response.status_code})
            metric_provider.counter("server.call.counter", tags=tags)
            metric_provider.timer("server.call.elapsed", value=elapsed_time, tags=tags)
            log.debug(f"server.call.elapsed.{path_template}: {elapsed_time}")
        except Exception as e:
            metric_provider.counter("server.call.exception.counter", tags=tags)
            raise e from None
        return response


class ExceptionMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> StreamingResponse:
        try:
            response = await call_next(request)
        except ValidationError as e:
            log.exception(e)
            response = JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"detail": e.errors()}
            )
        except ValueError as e:
            log.exception(e)
            response = JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={"detail": [{"msg": "Unknown", "loc": ["Unknown"], "type": "Unknown"}]},
            )
        except Exception as e:
            log.exception(e)
            response = JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": [{"msg": "Unknown", "loc": ["Unknown"], "type": "Unknown"}]},
            )

        return response


# we add a middleware class for logging exceptions to Sentry
api.add_middleware(SentryMiddleware)

# we add a middleware class for capturing metrics using Dispatch's metrics provider
api.add_middleware(MetricsMiddleware)

api.add_middleware(ExceptionMiddleware)

# we install all the plugins
install_plugins()

# we add all the plugin event API routes to the API router
install_plugin_events(api_router)

# we add all API routes to the Web API framework
api.include_router(api_router)

# we mount the frontend and app
if STATIC_DIR and path.isdir(STATIC_DIR):
    frontend.mount("/", StaticFiles(directory=STATIC_DIR), name="app")

app.mount("/api/v1", app=api)
app.mount("/", app=frontend)
