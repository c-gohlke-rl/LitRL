from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

OTHER_SITE = "https://example.org"


def test_any_site_may_call_the_api_but_without_credentials(client: TestClient) -> None:
    observed = client.get("/connect_four/observe", headers={"X-Game-Id": "alice", "Origin": OTHER_SITE})
    preflight = client.options(
        "/connect_four/play",
        headers={
            "Origin": OTHER_SITE,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-game-id",
        },
    )

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-headers"] == "x-game-id"
    for response in (observed, preflight):
        assert response.headers["access-control-allow-origin"] == "*"
        assert "access-control-allow-credentials" not in response.headers
