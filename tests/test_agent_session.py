"""Test du chemin complet est chargé : connecteur (simulé) -> parse -> registre -> analyse."""

from __future__ import annotations

import asyncio
import unittest.mock

import pytest

import main
from main import Filter, Metric


CSV_TEXT = "region,montant\nNord,100\nSud,250\nNord,60\n"


class _Tool:
    def __init__(self, name: str, props: list[str]) -> None:
        self._dict = {"name": name, "inputSchema": {"properties": {prop: {} for prop in props}}}

    def model_dump(self) -> dict:
        return self._dict


class _StubResponse:
    def model_dump(self) -> dict:
        return {"content": [{"type": "text", "text": CSV_TEXT}]}


class _StubConnectors:
    @staticmethod
    async def list_tools_async(*args, **kwargs) -> list[_Tool]:
        return [
            _Tool("search_files", ["query"]),
            _Tool("get_file_metadata", ["file_id"]),
            _Tool("download_file_content", ["file_id", "export_mime_type"]),
        ]

    @staticmethod
    async def call_tool_async(*args, **kwargs) -> _StubResponse:
        if kwargs.get("tool_name") == "get_file_metadata":
            class _Meta:
                def model_dump(self) -> dict:
                    return {"content": [{"type": "text", "text": '{"file": {"mimeType": "text/csv"}}'}]}
            return _Meta()
        return _StubResponse()


class _StubBeta:
    connectors = _StubConnectors()


@pytest.fixture()
def stubbed_connector(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    stub = _StubClient()
    monkeypatch.setattr(main, "_mistral_client", lambda: stub)
    return stub


class _StubClient:
    beta = _StubBeta()


def test_load_csv_full_path(stubbed_connector) -> None:
    meta = asyncio.run(main.load_csv("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view"))
    assert meta["rows"] == 3
    assert meta["columns"] == ["region", "montant"]
    dataset_id = meta["dataset_id"]
    result = asyncio.run(
        main.aggregate(dataset_id, ["region"], [Metric(column="montant", function="sum")], sort_by="sum_montant")
    )
    rows = {row["region"]: row for row in result["results"]}
    assert rows["Nord"]["sum_montant"] == 160.0
    assert rows["Sud"]["sum_montant"] == 250.0
    filtered = asyncio.run(
        main.filter_rows(dataset_id, [Filter(column="region", operator="==", value="Nord")])
    )
    assert filtered["rows"] == 2


def test_load_csv_rejects_non_drive_source(stubbed_connector) -> None:
    with pytest.raises(Exception, match="ressable|ressable".replace("ressable", "ne ressemble")):
        asyncio.run(main.load_csv("juste-un-nom-de-fichier.csv"))
