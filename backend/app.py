"""ASGI entry point for the FastAPI service."""

from .guarded_api import app

__all__ = ["app"]
