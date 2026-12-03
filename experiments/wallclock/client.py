"""Model-client setup with portable, explicitly supplied service credentials."""
from contextlib import asynccontextmanager
import os

import httpx

PLANNING_CHANNEL = "\n\n## Planning information channel\n"


def glm_payload(template, model, stream):
    payload = {key: value for key, value in template.items() if key != "extra_body"}
    payload.update(template.get("extra_body") or {})
    payload.update(model=model, stream=stream)
    if stream:
        payload["stream_options"] = {"include_usage": True}
    else:
        payload.pop("stream_options", None)
    return payload


def require_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} in your environment or .env before a live run.")
    return value


@asynccontextmanager
async def model_clients(*, planning):
    """No external requests are made until the scheduler sends a request."""
    jev_key = require_env("TYPESAFE_API_KEY")
    jev_base = os.environ.get("DYNAJEV_JEV_BASE_URL", "https://api.typesafe.ai/v1")
    jev_proxy = os.environ.get("DYNAJEV_JEV_PROXY_URL") or None
    async with httpx.AsyncClient(
        base_url=jev_base.rstrip("/") + "/",
        headers={"Authorization": "Bearer " + jev_key},
        proxy=jev_proxy, trust_env=False, timeout=90, follow_redirects=False,
    ) as jev:
        if not planning:
            yield None, jev
            return
        glm_base = require_env("DYNAJEV_WALLCLOCK_BASE_URL")
        glm_key = require_env("DYNAJEV_WALLCLOCK_API_KEY")
        async with httpx.AsyncClient(
            base_url=glm_base.rstrip("/") + "/",
            headers={"Authorization": "Bearer " + glm_key},
            trust_env=False, timeout=90, follow_redirects=False,
        ) as glm:
            yield glm, jev
