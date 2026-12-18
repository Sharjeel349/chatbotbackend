"""Serve FastAPI's interactive documentation from bundled files."""

from fastapi import Request
from fastapi.openapi.docs import (
    get_redoc_html, get_swagger_ui_html, get_swagger_ui_oauth2_redirect_html,
)


async def swagger_ui_html(request: Request):
    root = request.scope.get("root_path", "").rstrip("/")
    assets = root + "/api/static/docs/swagger"
    return get_swagger_ui_html(
        openapi_url=root + request.app.openapi_url,
        title=f"{request.app.title} - Swagger UI",
        oauth2_redirect_url=root + "/docs/oauth2-redirect",
        swagger_js_url=f"{assets}/swagger-ui-bundle.js",
        swagger_css_url=f"{assets}/swagger-ui.css",
        swagger_favicon_url=f"{assets}/favicon-32x32.png",
        swagger_ui_parameters={"validatorUrl": None},
    )


async def swagger_ui_redirect(request: Request):
    return get_swagger_ui_oauth2_redirect_html()


async def redoc_html(request: Request):
    root = request.scope.get("root_path", "").rstrip("/")
    return get_redoc_html(
        openapi_url=root + request.app.openapi_url,
        title=f"{request.app.title} - ReDoc",
        redoc_js_url=root + "/api/static/docs/redoc/redoc.standalone.js",
        redoc_favicon_url=root + "/api/static/docs/swagger/favicon-32x32.png",
        with_google_fonts=False,
    )
