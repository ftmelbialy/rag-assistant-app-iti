"""Small wrapper around the backend API."""
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))


class APIError(Exception):
    """An error with a message that is safe to show to the user."""


class APIClient:
    def __init__(self, base_url: str | None = None, timeout: float | None = None):
        base_url = base_url or os.getenv("API_BASE_URL")
        if not base_url:
            raise APIError("API_BASE_URL is not set. Copy frontend/.env.example to frontend/.env.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout or float(os.getenv("API_TIMEOUT", "320"))

    def _request(self, method: str, path: str, timeout: float, **kwargs) -> dict:
        try:
            response = requests.request(method, f"{self.base_url}{path}", timeout=timeout, **kwargs)
        except requests.Timeout as exc:
            raise APIError("The request took too long. The model may still be loading; try again.") from exc
        except requests.RequestException as exc:
            raise APIError(f"Cannot reach the backend at {self.base_url}. Is it running?") from exc

        if response.status_code == 422:
            raise APIError("Please enter a question between 3 and 1000 characters.")
        if response.status_code == 503:
            raise APIError(self._detail(response, "The language model is unavailable."))
        if not response.ok:
            raise APIError(f"The backend returned an error (HTTP {response.status_code}).")
        try:
            return response.json()
        except ValueError as exc:
            raise APIError("The backend sent an unreadable response.") from exc

    @staticmethod
    def _detail(response: requests.Response, fallback: str) -> str:
        try:
            return str(response.json()["detail"])
        except (ValueError, KeyError, TypeError):
            return fallback

    def health(self) -> dict:
        return self._request("GET", "/health", timeout=10)

    def query(self, question: str) -> dict:
        return self._request("POST", "/query", timeout=self.timeout, json={"question": question})
