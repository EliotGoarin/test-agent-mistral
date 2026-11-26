"""Tests hors ligne des outils fixes de l'agent analyste-donnees.

Aucun appel réseau et aucun modèle : les données sont injectées dans le
registre, et la couche connecteur est simulée.
"""

from __future__ import annotations

import asyncio

import pandas as pd
import pytest

import main
from main import Filter, Metric

SALES = pd.DataFrame(
    {
        "region": ["Nord", "Sud", "Nord", "Est", "Sud", "Ouest"],
        "produit": ["A", "B", "A", "C", "A", "B"],
        "montant": [100.0, 250.5, 60.0, None, 300.0, 120.0],
        "quantite": [1, 2, 1, 3, 4, 2],
        "date": ["2024-01-05", "2024-02-01", "2024-02-10", "2024-03-01", "2024-03-15", "2024-04-02"],
    }
)


def register(name: str = "ventes.csv", df: pd.DataFrame | None = None) -> str:
    return main._register(main._Dataset(name=name, df=df if df is not None else SALES.copy(), source="test"))


def test_extract_file_id() -> None:
    assert main._extract_file_id("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view") == "1AbCdEfGhIjKlMnOp"
    assert main._extract_file_id("https://drive.google.com/open?id=1AbCdEfGhIjKlMnOp") == "1AbCdEfGhIjKlMnOp"
    assert main._extract_file_id("1AbCdEfGhIjKlMnOp") == "1AbCdEfGhIjKlMnOp"
    assert main._extract_file_id("rapport.csv") is None


def test_parse_csv_autodetect() -> None:
    frame = main._parse_csv("a;b\n1;2\n3;4\n")
    assert list(frame.columns) == ["a", "b"] and frame.shape == (2, 2)
    frame = main._parse_csv("x,y\np,1\nq,2\n")
    assert frame.shape == (2, 2)
    with pytest.raises(Exception, match="CSV"):
        main._parse_csv("")


def test_describe_columns() -> None:
    dataset_id = register()
    result = asyncio.run(main.describe_columns(dataset_id))
    assert result["rows"] == 6 and result["columns"] == list(SALES.columns)
    montant = next(col for col in result["columns_detail"] if col["column"] == "montant")
    assert montant["missing"] == 1
    assert montant["min"] == 60.0 and montant["max"] == 300.5 - 0.5  # 300.0
    region = next(col for col in result["columns_detail"] if col["column"] == "region")
    assert {"value": "Nord", "count": 2} in region["top_values"]


def test_aggregate_by_group() -> None:
    dataset_id = register()
    result = asyncio.run(
        main.aggregate(dataset_id, ["region"], [Metric(column="montant", function="sum")], sort_by="sum_montant")
    )
    rows = {row["region"]: row for row in result["results"]}
    assert rows["Nord"]["sum_montant"] == 160.0
    assert rows["Nord"]["rows"] == 2
    assert rows["Est"]["sum_montant"] is None  # aucun montant numérique
    assert result["total_groups"] == 4 and result["source_rows"] == 6
    assert result["results"][0]["region"] == "Sud"  # tri descendant par somme


def test_aggregate_no_group() -> None:
    dataset_id = register()
    result = asyncio.run(
        main.aggregate(dataset_id, [], [Metric(column="quantite", function="mean"), Metric(column="region", function="nunique")])
    )
    assert result["results"][0]["mean_quantite"] == 2.166667
    assert result["results"][0]["nunique_region"] == 4
    assert result["results"][0]["rows"] == 6


def test_filter_chain() -> None:
    dataset_id = register()
    filtered = asyncio.run(
        main.filter_rows(dataset_id, [Filter(column="region", operator="in", value=["Nord", "Sud"])])
    )
    assert "2 lignes correspondent sur 6" not in filtered["message"]
    assert filtered["rows"] == 4
    view_id = filtered["dataset_id"]
    again = asyncio.run(
        main.aggregate(view_id, ["region"], [Metric(column="quantite", function="mean")], sort_by="mean_quantite")
    )
    assert again["results"][-1]["region"] == "Nord" and again["results"][-1]["mean_quantite"] == 1.0
    both = asyncio.run(
        main.filter_rows(view_id, [Filter(column="quantite", operator=">=", value=2), Filter(column="produit", operator="==", value="A")])
    )
    assert both["rows"] == 1
    line = both["message"]
    assert line.startswith("1 lignes")


def test_filter_text_and_null() -> None:
    dataset_id = register()
    contains = asyncio.run(main.filter_rows(dataset_id, [Filter(column="produit", operator="contains", value="A")]))
    assert contains["rows"] == 3
    null = asyncio.run(main.filter_rows(dataset_id, [Filter(column="montant", operator="isnull")]))
    assert null["rows"] == 1
    between = asyncio.run(main.filter_rows(dataset_id, [Filter(column="montant", operator="between", value=[100, 250])]))
    assert between["rows"] == 2
    assert asyncio.run(main.filter_rows(dataset_id, [Filter(column="montant", operator="between", value=[100, 300])]))["rows"] == 4


def test_unknown_column_and_dataset() -> None:
    dataset_id = register()
    with pytest.raises(Exception, match="inconnue"):
        asyncio.run(main.filter_rows(dataset_id, [Filter(column="inexistant", operator="==", value=1)]))
    with pytest.raises(Exception, match="inconnu"):
        asyncio.run(main.aggregate("nimportequoi", [], [Metric(column="montant", function="sum")]))
    with pytest.raises(Exception, match="d'abord"):
        asyncio.run(main.aggregate("", [], [Metric(column="montant", function="sum")]))


def test_sort_by_invalid_label() -> None:
    dataset_id = register()
    with pytest.raises(Exception, match="sort_by"):
        asyncio.run(
            main.aggregate(dataset_id, ["region"], [Metric(column="montant", function="sum")], sort_by="somme")
        )


def test_preview_rows_cap_and_pagination() -> None:
    dataset_id = register()
    full = asyncio.run(main.preview_rows(dataset_id, limit=99))
    assert full["shown"] == 6 and len(full["rows"]) == 6
    page = asyncio.run(main.preview_rows(dataset_id, limit=2, offset=1))
    assert page["shown"] == 2 and page["rows"][0]["produit"] == "B"


def test_registry_eviction() -> None:
    first = register("premier.csv")
    for index in range(20):
        register(f"fichier-{index}.csv")
    with pytest.raises(Exception, match="inconnu"):
        asyncio.run(main.describe_columns(first))


def test_resolve_content_call(monkeypatch):
    class _Tools:
        @staticmethod
        async def list_tools_async(*args, **kwargs):
            class _Response:
                tools = [
                    {"name": "search_files", "inputSchema": {"properties": {"query": {"type": "string"}}}},
                    {"name": "download_file", "inputSchema": {"properties": {"file_id": {"type": "string"}}}},
                    {"name": "read_file_notes", "inputSchema": {"properties": {"note_id": {"type": "string"}}}},
                ]

            return _Response()

    class _StubClient:
        beta = type("Beta", (), {"connectors": _Tools})()

    monkeypatch.setattr(main, "_mistral_client", lambda: _StubClient())
    tool_name, arguments = asyncio.run(main._resolve_content_call("1AbCdEfGhIjKlMnOp"))
    assert tool_name == "download_file"
    assert arguments == {"file_id": "1AbCdEfGhIjKlMnOp"}


def test_content_text_extraction() -> None:
    text = main._content_text_from_tool_result({"content": [{"type": "text", "text": "a,b\n1,2\n"}]})
    assert text == "a,b\n1,2\n"
    with pytest.raises(Exception, match="sans texte"):
        main._content_text_from_tool_result({"content": [{"type": "image"}]})
