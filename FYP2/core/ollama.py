"""All inference stays on the local Ollama server."""

import requests

from FYP2.core.config import LOCAL_OLLAMA


def local_models():
    """Only accept installed models with local weights, including the latest aliases."""
    with requests.Session() as client:
        client.trust_env = False  # A system HTTP proxy must never see prompts.
        response = client.get(f"{LOCAL_OLLAMA}/api/tags", timeout=3, allow_redirects=False)
        response.raise_for_status()
        models = response.json()["models"]

    names = set()
    for model in models:
        name = model["name"]
        if model.get("remote_host") or model.get("remote_model") or not model.get("size"):
            continue
        if name.lower().endswith((":cloud", "-cloud")):
            continue
        names.add(name)
        if name.endswith(":latest"):
            names.add(name.removesuffix(":latest"))
    return names


def post(endpoint, *, json, timeout, stream=False):
    """Check for a local model before sending student or policy text."""
    model = json["model"]
    if model not in local_models():
        raise requests.RequestException(f"Model {model!r} is unavailable offline")

    with requests.Session() as client:
        client.trust_env = False
        response = client.post(
            f"{LOCAL_OLLAMA}/api/{endpoint}", json=json, timeout=timeout,
            stream=stream, allow_redirects=False,
        )
        if response.is_redirect:
            response.close()
            raise requests.RequestException("Local Ollama returned a redirect")
        response.raise_for_status()
        return response
