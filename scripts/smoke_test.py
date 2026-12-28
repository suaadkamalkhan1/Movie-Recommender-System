"""Launch loopback servers on temporary ports and check the prepared application."""
from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def server(module, args, health):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    with subprocess.Popen([sys.executable, "-m", module, *args, port], cwd=ROOT) as proc:
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=40) as client:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline and proc.poll() is None:
                    try:
                        client.get(health).raise_for_status()
                    except httpx.ConnectError:
                        time.sleep(0.25)
                        continue
                    yield client
                    return
                raise RuntimeError(f"Could not start {module}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def main():
    ui_args = ["run", "app.py", "--server.headless", "true", "--server.address", "127.0.0.1", "--server.port"]
    api_args = ["app.backend.main:app", "--host", "127.0.0.1", "--port"]
    with server("streamlit", ui_args, "/_stcore/health") as ui, server("uvicorn", api_args, "/health") as api:
        assert "streamlit" in ui.get("/").raise_for_status().text.lower()
        api.get("/docs").raise_for_status()
        info = api.get("/models/metrics").raise_for_status().json()["selected_production_model"]
        result = api.get("/movies/search", params={"q": "The Matrix"}).raise_for_status().json()
        mid = result[0]["movieId"]
        assert api.get(f"/movies/{mid}").raise_for_status().json()["display_title"] == "The Matrix (1999)"
        similar = api.get(f"/recommendations/{mid}").raise_for_status().json()
        assert similar["model_used"] == info["model_key"]
        assert similar["recommendations"]
        credits = api.get("/credits/search", params={"q": "Toy Story"}).raise_for_status().json()
        assert credits[0]["tmdb_id"] == 862
        crew = api.get("/credits/862/recommendations").raise_for_status().json()
        assert crew["query_credit"]["title"] == "Toy Story" and crew["recommendations"]
        picks = api.post("/recommendations/personalized", json={
            "liked_movie_ids": [1, mid], "preferred_genres": ["Comedy"], "top_n": 3
        }).raise_for_status().json()
        assert picks["strategy"] == info["personalization"]["model"]
        assert len(picks["recommendations"]) == 3
        for movie in picks["recommendations"]:
            assert "Comedy" in movie["genres"] and movie["movieId"] not in [1, mid]
            assert movie["explanation"]
        print("Streamlit and API smoke checks passed", info["model_key"], picks["strategy"])


if __name__ == "__main__":
    main()
