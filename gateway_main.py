"""Run the voice assistant through the GenAI Lab OpenAI-compatible gateway."""

from __future__ import annotations

import httpx
from openai import OpenAI

import main


def gateway_client(*, azure_endpoint: str, api_key: str, **_unused: object) -> OpenAI:
    """Compatibility adapter for the original AzureOpenAI construction call."""
    return OpenAI(
        base_url=azure_endpoint.rstrip("/"),
        api_key=api_key,
        http_client=httpx.Client(verify=False),
    )


# main.VoiceAssistant constructs this symbol at runtime. Replacing it allows
# the existing accessible GUI and audio pipeline to use the MaaS gateway.
main.AzureOpenAI = gateway_client

if __name__ == "__main__":
    try:
        settings = main.Settings.from_environment()
        main.App(main.VoiceAssistant(settings)).mainloop()
    except Exception as exc:
        raise SystemExit(f"Startup failed: {exc}") from exc
