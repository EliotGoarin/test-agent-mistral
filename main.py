"""Agent analyste de données conversationnel (Mistral Agents SDK).

L'utilisateur donne un lien Google Drive vers un fichier CSV, puis pose ses
questions en langage naturel. L'agent récupère le fichier avec la connexion
Google Drive de l'utilisateur (connecteur Mistral), et répond avec des outils
fixes : chargement, description des colonnes, filtrage et agrégats. Aucune
exécution de code arbitraire : pas de sandbox, pas de shell, uniquement les
fonctions déclarées ci-dessous.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from mistralai import agents

logger = logging.getLogger(__name__)

CONNECTOR_NAME = "google_drive_mcp"

MAX_DATASETS = 8
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_PREVIEW_ROWS = 20
MAX_AGGREGATION_ROWS = 200
DEFAULT_AGGREGATION_ROWS = 25

# ---------------------------------------------------------------------------
# Registre des jeux de données du worker
# ---------------------------------------------------------------------------


@dataclass
class _Dataset:
    name: str
    df: pd.DataFrame
    source: str
    derived_from: str | None = None
    description: str = ""

    def meta(self, dataset_id: str) -> dict[str, Any]:
        return {
            "dataset_id": dataset_id,
            "file_name": self.name,
            "source": self.source,
            "derived_from": self.derived_from,
            "rows": int(len(self.df)),
            "columns": list(map(str, self.df.columns)),
        }


_DATASETS: OrderedDict[str, _Dataset] = OrderedDict()
_DESCRIPTIONS: dict[str, str] = {}


def _register(dataset: _Dataset) -> str:
    dataset_id = uuid.uuid4().hex[:12]
    _DATASETS[dataset_id] = dataset
    _DATASETS.move_to_end(dataset_id)
    while len(_DATASETS) > MAX_DATASETS:
        _DATASETS.popitem(last=False)
    return dataset_id


def _resolve(dataset_id: str) -> _Dataset:
    key = (dataset_id or "").strip()
    if not key:
        raise agents.ToolError(
            "Il faut d'abord charger un fichier avec load_csv, puis passer son "
            "dataset_id aux autres outils."
        )
    if key in _DATASETS:
        _DATASETS.move_to_end(key)
        return _DATASETS[key]
    known = ", ".join(_DATASETS) if _DATASETS else "(aucun : appelez load_csv d'abord)"
    raise agents.ToolError(
        f"dataset_id inconnu : '{key}'. Utilisez un dataset_id renvoyé par "
        f"load_csv ou filter_rows dans cette conversation. Jeux de données connus : "
        f"{known}. Si aucun ne correspond, redemandez le lien du fichier et "
        "rechargez-le avec load_csv."
    )


# ---------------------------------------------------------------------------
# Couche connecteur Google Drive
# ---------------------------------------------------------------------------


def _mistral_client() -> Any:
    """Client Mistral : identité de déploiement/OBO sur le worker, clé API en local."""
    api_key = os.environ.get("MISTRAL_API_KEY", "")
    try:
        from mistralai.workflows.core.temporal.context_handler_interceptor import (
            retrieve_context,
        )

        if retrieve_context() is not None:
            from mistralai.workflows.client import get_mistral_client

            return get_mistral_client()
    except Exception:
        pass
    if not api_key:
        raise agents.ToolError(
            "Aucune identité Mistral disponible pour le connecteur Google Drive "
            "(MISTRAL_API_KEY non défini)."
        )
    from mistralai.client import Mistral

    return Mistral(api_key=api_key)


def _tool_param_names(tool: dict[str, Any]) -> dict[str, Any]:
    schema = tool.get("inputSchema") or tool.get("input_schema") or {}
    return dict(schema.get("properties") or {})


def _tools_text(tool: dict[str, Any]) -> str:
    schema = tool.get("inputSchema") or tool.get("input_schema") or {}
    try:
        return json.dumps(schema, ensure_ascii=False)
    except TypeError:
        return str(schema)


def _extract_file_id(source: str) -> str | None:
    source = (source or "").strip()
    match = re.search(r"/file/d/([A-Za-z0-9_-]{10,})", source)
    if match:
        return match.group(1)
    match = re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", source)
    if match:
        return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{15,}", source):
        return source
    return None


async def _list_drive_tools() -> list[dict[str, Any]]:
    client = _mistral_client()
    response = await client.beta.connectors.list_tools_async(
        connector_id_or_name=CONNECTOR_NAME
    )
    tools = response if isinstance(response, list) else (getattr(response, "tools", None) or [])
    dumped: list[dict[str, Any]] = []
    for tool in tools:
        data = tool.model_dump() if hasattr(tool, "model_dump") else tool
        dumped.append(data if isinstance(data, dict) else {"name": str(data)})
    return dumped


def _content_text_from_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        result = result.model_dump() if hasattr(result, "model_dump") else {"content": []}
    content = result.get("content") or result.get("contents") or []
    items = content if isinstance(content, list) else [content]
    texts: list[str] = []
    kinds: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            kinds.add(type(item).__name__)
            continue
        kinds.add(str(item.get("type", "?")))
        if item.get("type") == "text" and item.get("text"):
            texts.append(str(item["text"]))
        elif item.get("type") == "resource":
            resource = item.get("resource") or {}
            if resource.get("text"):
                texts.append(str(resource["text"]))
    value = result.get("text")
    if isinstance(value, str) and value:
        texts.append(value)
    if not texts:
        raise agents.ToolError(
            "Le connecteur Google Drive a répondu sans texte exploitable "
            f"(types reçus : {sorted(kinds) or 'sans contenu'}). Le fichier est "
            "peut-être absent ou binaire ; demandez un fichier CSV."
        )
    return "\n".join(texts)


_CONTENT_RANK = (("download", 0), ("export", 1), ("read", 2), ("get", 3), ("fetch", 4), ("open", 5))
_ID_KEYS = {"file_id", "fileid", "id", "resource_id", "document_id", "file", "fileid_"}


def _rank_tool(name: str) -> int:
    lowered = name.lower()
    return next((rank for token, rank in _CONTENT_RANK if token in lowered), 99)


async def _resolve_content_call(file_id: str) -> tuple[str, dict[str, Any]]:
    tools = await _list_drive_tools()
    if not tools:
        raise agents.ToolError(
            "Le connecteur Google Drive n'expose aucun outil. Vérifiez que la "
            "connexion Google Drive est bien active dans Mistral Studio."
        )
    candidates: list[tuple[dict[str, Any], list[str]]] = []
    for tool in tools:
        params = _tool_param_names(tool)
        id_keys = [
            name
            for name in params
            if name.lower() in _ID_KEYS or name.lower().endswith("_id")
        ]
        if id_keys:
            candidates.append((tool, id_keys))
    if not candidates:
        available = ", ".join(sorted(str(tool.get("name")) for tool in tools))
        raise agents.ToolError(
            "Aucun outil du connecteur Google Drive ne prend un identifiant de "
            f"fichier. Outils disponibles : {available}."
        )
    candidates.sort(key=lambda pair: _rank_tool(str(pair[0].get("name", ""))))
    tool, id_keys = candidates[0]
    return str(tool.get("name")), {id_keys[0]: file_id}


async def _file_mime_type(file_id: str, metadata_tool: str) -> str | None:
    try:
        raw = await _call_drive_tool(metadata_tool, {"file_id": file_id})
    except Exception:
        return None
    text = _content_text_from_tool_result(raw)
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        match = re.search(r'"mimeType"\s*:\s*"([^"]+)"', text)
        return match.group(1) if match else None
    file_obj = payload.get("file") if isinstance(payload, dict) and isinstance(payload.get("file"), dict) else payload
    for key in ("mimeType", "mime_type"):
        if isinstance(file_obj, dict) and file_obj.get(key):
            return str(file_obj[key])
    return None


_EXPORTABLE_PREFIXES = ("application/vnd.google-apps.", "application/vnd.openxmlformats")


async def _fetch_csv_text(file_id: str) -> str:
    tools = await _list_drive_tools()
    by_name = {str(tool.get("name")): tool for tool in tools}
    if by_name.get("download_file_content"):
        tool_name = "download_file_content"
        arguments: dict[str, Any] = {"file_id": file_id}
        metadata_tool = "get_file_metadata" if by_name.get("get_file_metadata") else None
    else:
        tool_name, arguments = await _resolve_content_call(file_id)
        metadata_tool = next(
            (name for name in by_name if "metadata" in name.lower()), None
        )
    mime = await _file_mime_type(file_id, metadata_tool) if metadata_tool else None
    export_key = (
        "export_mime_type"
        if "export_mime_type" in _tool_param_names(by_name.get(tool_name, {}))
        else None
    )

    async def attempt(with_export: bool) -> Any:
        call_args = dict(arguments)
        if with_export and export_key:
            call_args[export_key] = "text/csv"
        return await _call_drive_tool(tool_name, call_args)

    needs_export = bool(mime and mime.startswith(_EXPORTABLE_PREFIXES))
    try:
        raw = await attempt(needs_export)
    except agents.ToolError:
        raise
    except Exception as exc:
        if not needs_export and export_key:
            try:
                raw = await attempt(True)
            except Exception:
                raise agents.ToolError(
                    f"Le téléchargement du fichier {file_id} a échoué ({exc})."
                ) from exc
        else:
            raise agents.ToolError(
                f"Le téléchargement du fichier {file_id} a échoué ({exc})."
            ) from exc
    return _content_text_from_tool_result(raw)


def _parse_csv(text: str) -> pd.DataFrame:
    size = len(text.encode("utf-8", errors="replace"))
    if size > MAX_FILE_BYTES:
        raise agents.ToolError(
            f"Le fichier dépasse {MAX_FILE_BYTES // (1024 * 1024)} Mo "
            f"({size // (1024 * 1024)} Mo). Chargez un extrait plus petit."
        )
    head = text.lstrip()[:512].lstrip("\ufeff")
    if head.startswith(("%PDF", "<?xml", "PK\u0003\u0004")):
        raise agents.ToolError(
            "Le fichier récupéré n'est pas un CSV (contenu binaire ou PDF). "
            "Demandez à l'utilisateur un fichier CSV."
        )
    frame = None
    errors: list[str] = []
    attempts = (
        {"sep": None, "engine": "python"},
        {"sep": ",", "engine": "python"},
        {"sep": ";", "engine": "python"},
        {"sep": "\t", "engine": "python"},
    )
    for kwargs in attempts:
        try:
            candidate = pd.read_csv(io.StringIO(text), on_bad_lines="skip", **kwargs)
        except Exception as exc:
            errors.append(f"sep={kwargs.get('sep') or 'auto'}: {exc}")
            continue
        if candidate.shape[0] > 0 and candidate.shape[1] > 0:
            frame = candidate
            break
        errors.append(f"sep={kwargs.get('sep') or 'auto'}: forme {candidate.shape}")
    if frame is None:
        raise agents.ToolError(
            "Impossible de lire le contenu comme un CSV. Détails : "
            + " ; ".join(errors[:4])
        )
    if len(frame.columns) != len(set(map(str, frame.columns))):
        counts: dict[str, int] = {}
        deduped = []
        for column in map(str, frame.columns):
            counts[column] = counts.get(column, 0) + 1
            deduped.append(column if counts[column] == 1 else f"{column}.{counts[column]}")
        frame.columns = deduped
    return frame


# ---------------------------------------------------------------------------
# Outils fixes exposés au modèle
# ---------------------------------------------------------------------------


class Filter(BaseModel):
    column: str = Field(description="Nom exact d'une colonne du jeu de données.")
    operator: Literal[
        "==", "!=", ">", ">=", "<", "<=",
        "contains", "not_contains", "in", "not_in", "between",
        "isnull", "notnull", "startswith", "endswith",
    ] = Field(
        description="Opérateur : ==, !=, >, >=, <, <=, contains, not_contains, "
        "in, not_in, between, isnull, notnull, startswith, endswith."
    )
    value: Any = Field(
        default=None,
        description="Valeur comparée. Pour in/not_in : une liste. Pour between : "
        "[min, max] bornes incluses. Pour isnull/notnull : laisser vide.",
    )


class Metric(BaseModel):
    column: str = Field(description="Colonne à agréger.")
    function: Literal[
        "sum", "mean", "median", "min", "max", "count",
        "nunique", "std", "var", "first", "last",
    ] = Field(
        description="Fonction : sum, mean, median, min, max, count, nunique, "
        "std, var, first, last."
    )


@agents.tool(annotations=agents.ToolAnnotations(read_only_hint=True))
async def load_csv(
    source: Annotated[
        str,
        Field(
            description="Lien Google Drive du fichier, par exemple "
            "https://drive.google.com/file/d/FILE_ID/view, ou FILE_ID direct."
        ),
    ],
    name: Annotated[str | None, Field(description="Nom humain optionnel du jeu de données.")] = None,
) -> dict[str, Any]:
    """Charge un fichier CSV depuis Google Drive avec la connexion Drive de \
l'utilisateur.

    Récupère le fichier via le connecteur Google Drive de l'utilisateur, lit le
    CSV, détecte les types et enregistre un jeu de données. Renvoie le
    dataset_id, le nombre de lignes et la liste des colonnes. Tous les autres
    outils exigent ce dataset_id ensuite.
    """
    file_id = _extract_file_id(source)
    if file_id is None:
        raise agents.ToolError(
            f"'{source}' ne ressemble ni à un lien Google Drive ni à un "
            "identifiant de fichier. Demandez un lien de la forme "
            "https://drive.google.com/file/d/FILE_ID/view."
        )
    text = await _fetch_csv_text(file_id)
    frame = _parse_csv(text)
    dataset = _Dataset(name=name or file_id, df=frame, source=source[:300])
    dataset_id = _register(dataset)
    meta = dataset.meta(dataset_id)
    meta["columns_detail"] = _columns_summary(frame)
    return meta


async def _call_drive_tool(tool_name: str, arguments: dict[str, Any]) -> Any:
    """Appelle un outil du connecteur via la plateforme (OBO) ou la clé API."""
    try:
        from mistralai.workflows.core.temporal.context_handler_interceptor import (
            retrieve_context,
        )

        in_workflow = retrieve_context() is not None
    except Exception:
        in_workflow = False
    if in_workflow:
        from mistralai.workflows.plugins.mistralai.connectors import activities

        return await activities.connector_tool_call(
            connector_id_or_name=CONNECTOR_NAME,
            tool_name=tool_name,
            arguments=arguments,
        )
    client = _mistral_client()
    response = await client.beta.connectors.call_tool_async(
        connector_id_or_name=CONNECTOR_NAME,
        tool_name=tool_name,
        arguments=arguments,
    )
    return response.model_dump() if hasattr(response, "model_dump") else response


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return str(value)
    if hasattr(value, "item") and not isinstance(value, (int, float)):
        return _json_value(value.item())
    if isinstance(value, float):
        rounded = round(float(value), 6)
        return int(rounded) if rounded.is_integer() else rounded
    if isinstance(value, int):
        return value
    return str(value)


def _columns_summary(frame: pd.DataFrame) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for column in frame.columns:
        series = frame[column]
        info: dict[str, Any] = {
            "column": str(column),
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        info["numeric_values"] = int(len(numeric))
        if len(numeric) > 1:
            info["min"] = _json_value(numeric.min())
            info["max"] = _json_value(numeric.max())
            info["mean"] = _json_value(numeric.mean())
        try:
            top = series.astype(str).value_counts(dropna=True).head(5)
            info["top_values"] = [
                {"value": _json_value(value), "count": int(count)}
                for value, count in top.items()
            ]
        except ValueError:
            info["top_values"] = []
        summary.append(info)
    return summary


@agents.tool(annotations=agents.ToolAnnotations(read_only_hint=True))
async def describe_columns(
    dataset_id: Annotated[str, Field(description="dataset_id renvoyé par load_csv.")],
) -> dict[str, Any]:
    """Décrit les colonnes : type détecté, valeurs manquantes, min/max, valeurs \
fréquentes.

    À utiliser au début de l'analyse et dès que l'utilisateur demande une
    description du fichier. Renvoie, pour chaque colonne : type, valeurs
    manquantes, valeurs distinctes, min/max/moyenne pour les colonnes
    numériques et les 5 valeurs les plus fréquentes.
    """
    dataset = _resolve(dataset_id)
    return {**dataset.meta(dataset_id), "columns_detail": _columns_summary(dataset.df)}


def _mask_for(series: pd.Series, f: Filter) -> pd.Series:
    op = f.operator.lower()
    if op == "isnull":
        return series.isna()
    if op == "notnull":
        return series.notna()
    if op in ("in", "not_in"):
        if not isinstance(f.value, (list, tuple)):
            raise agents.ToolError("L'opérateur 'in'/'not_in' attend une liste de valeurs.")
        values = [_json_value(value) for value in f.value]
        match = series.isin(values) | series.astype(str).isin([str(value) for value in values])
        return match if op == "in" else ~match
    if op == "between":
        if not isinstance(f.value, (list, tuple)) or len(f.value) != 2:
            raise agents.ToolError("'between' attend une liste de deux valeurs [min, max].")
        numbers = pd.to_numeric(series, errors="coerce")
        low = pd.to_numeric(pd.Series([f.value[0]]), errors="coerce").iloc[0]
        high = pd.to_numeric(pd.Series([f.value[1]]), errors="coerce").iloc[0]
        if pd.isna(low) or pd.isna(high):
            raise agents.ToolError("Les bornes de 'between' doivent être numériques.")
        return numbers.between(float(low), float(high))
    if op in ("contains", "not_contains", "startswith", "endswith"):
        needle = str(f.value if f.value is not None else "").casefold()
        text = series.astype(str).str.casefold()
        if op == "contains":
            match = text.str.contains(needle, regex=False)
        elif op == "startswith":
            match = text.str.startswith(needle)
        else:
            match = text.str.endswith(needle)
        match = match.fillna(False)
        return ~match if op == "not_contains" else match
    if op in ("equals", "not_equals", "gt", "ge", "lt", "le"):
        op = {"equals": "==", "not_equals": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}[op]
    if op in ("==", "!=", ">", ">=", "<", "<="):
        if f.value is None:
            if op == "==":
                return series.isna()
            if op == "!=":
                return series.notna()
        numeric = pd.to_numeric(series, errors="coerce")
        target = pd.to_numeric(pd.Series([f.value]), errors="coerce").iloc[0]
        valid = numeric.notna()
        if pd.isna(target):
            left = series.astype(str).str.casefold()
            right = str(_json_value(f.value)).casefold()
            equal = (left == right).fillna(False)
            if op == "==":
                return equal
            if op == "!=":
                return ~equal
            raise agents.ToolError(
                f"L'opérateur '{op}' exige une valeur numérique pour '{f.value}'."
            )
        value = float(target)
        matches = pd.Series(False, index=series.index)
        sub = numeric[valid]
        if op == "==":
            matches[valid] = sub == value
        elif op == "!=":
            matches[valid] = sub != value
        elif op == ">":
            matches[valid] = sub > value
        elif op == ">=":
            matches[valid] = sub >= value
        elif op == "<":
            matches[valid] = sub < value
        else:
            matches[valid] = sub <= value
        if op == "!=":
            return series.isna() | matches
        return matches
    raise agents.ToolError(f"Opérateur non supporté : '{f.operator}'.")


@agents.tool(annotations=agents.ToolAnnotations(read_only_hint=True))
async def filter_rows(
    dataset_id: Annotated[
        str,
        Field(description="dataset_id du jeu de données d'origine ou view_id filtré."),
    ],
    filters: Annotated[list[Filter], Field(description="Conditions appliquées ensemble (ET logique).")],
) -> dict[str, Any]:
    """Filtre les lignes selon des conditions fixes et renvoie une nouvelle vue \
identifiée.

    Crée une vue filtrée (ET logique entre les conditions) : son view_id peut
    ensuite être passé à aggregate, preview_rows ou filter_rows. Opérateurs
    supportés uniquement : == != > >= < <= contains not_contains in not_in
    between isnull notnull startswith endswith.
    """
    dataset = _resolve(dataset_id)
    if not filters:
        raise agents.ToolError("Passez au moins une condition dans 'filters'.")
    frame = dataset.df
    mask = pd.Series(True, index=frame.index)
    applied: list[dict[str, Any]] = []
    for f in filters:
        if f.column not in frame.columns:
            raise agents.ToolError(
                f"Colonne inconnue : '{f.column}'. Colonnes disponibles : "
                f"{list(map(str, frame.columns))}."
            )
        mask &= _mask_for(frame[f.column], f)
        applied.append({"column": f.column, "operator": f.operator, "value": _json_value(f.value)})
    filtered = frame[mask]
    view = _Dataset(
        name=f"{dataset.name} (filtré)",
        df=filtered,
        source=dataset.source,
        derived_from=dataset_id,
        description="Vue filtrée : " + json.dumps(applied, ensure_ascii=False),
    )
    view_id = _register(view)
    return {
        **view.meta(view_id),
        "applied_filters": applied,
        "message": f"{len(filtered)} lignes correspondent sur {len(frame)} "
        f"(view_id={view_id}).",
    }


@agents.tool(annotations=agents.ToolAnnotations(read_only_hint=True))
async def aggregate(
    dataset_id: Annotated[str, Field(description="dataset_id ou view_id filtré.")],
    group_by: Annotated[list[str], Field(description="Colonnes de regroupement (au moins une).")],
    metrics: Annotated[list[Metric], Field(description="Métriques à calculer (au moins une).")],
    sort_by: Annotated[
        str | None,
        Field(description="Colonne de tri du résultat : colonne de regroupement ou "
        "métrique, ex. 'sum_montant'."),
    ] = None,
    ascending: Annotated[bool, Field(description="Ordre de tri croissant.")] = False,
    limit: Annotated[int, Field(description="Nombre maximum de lignes renvoyées (max 200).")] = DEFAULT_AGGREGATION_ROWS,
) -> dict[str, Any]:
    """Calcule des agrégats par groupe : somme, moyenne, médiane, min, max, \
comptage, valeurs distinctes.

    Appliqué au jeu de données ou à une vue filtrée (view_id). Renvoie, par
    groupe, l'effectif 'rows' et chaque métrique demandée sous la forme
    '<fonction>_<colonne>' (ex. sum_montant), Triées selon sort_by/ascending,
    limitées à 'limit' lignes (max 200). Si group_by est une liste vide, une
    seule ligne est renvoyée pour tout le dataset.
    """
    dataset = _resolve(dataset_id)
    frame = dataset.df
    if not metrics:
        raise agents.ToolError("Passez au moins une métrique dans 'metrics'.")
    for column in group_by:
        if column not in frame.columns:
            raise agents.ToolError(
                f"Colonne inconnue : '{column}'. Colonnes disponibles : "
                f"{list(map(str, frame.columns))}."
            )
    records: list[dict[str, Any]] = []
    if group_by:
        grouped = frame.groupby(group_by, dropna=False, observed=True)
        for keys, sub in grouped:
            keys = keys if isinstance(keys, tuple) else (keys,)
            row: dict[str, Any] = {
                column: _json_value(key) for column, key in zip(group_by, keys)
            }
            for metric in metrics:
                label, value = _apply_metric(sub, metric)
                row[label] = value
            row["rows"] = int(len(sub))
            records.append(row)
    else:
        row = {}
        for metric in metrics:
            label, value = _apply_metric(frame, metric)
            row[label] = value
        row["rows"] = int(len(frame))
        records.append(row)
    labels = [f"{metric.function}_{metric.column}" for metric in metrics]
    if sort_by:
        available = set(group_by) | set(labels) | {"rows"}
        if sort_by not in available:
            raise agents.ToolError(
                f"sort_by='{sort_by}' n'est pas une colonne du résultat. Colonnes "
                f"disponibles : {sorted(available)}."
            )
        with_value = [record for record in records if record.get(sort_by) is not None]
        without = [record for record in records if record.get(sort_by) is None]
        with_value.sort(
            key=lambda record: (
                isinstance(record.get(sort_by), str),
                str(record.get(sort_by)) if isinstance(record.get(sort_by), str) else (record.get(sort_by) or 0),
            ),
            reverse=not ascending,
        )
        records = with_value + without
    total_groups = len(records)
    limit = max(1, min(int(limit or DEFAULT_AGGREGATION_ROWS), MAX_AGGREGATION_ROWS))
    shown = records[:limit]
    return {
        "dataset_id": dataset_id,
        "file_name": dataset.name,
        "group_by": list(group_by),
        "metrics": [{"column": m.column, "function": m.function} for m in metrics],
        "total_groups": total_groups,
        "source_rows": int(len(frame)),
        "shown": len(shown),
        "truncated": total_groups > len(shown),
        "results": shown,
    }


def _apply_metric(sub: pd.DataFrame, metric: Metric) -> tuple[str, Any]:
    label = f"{metric.function}_{metric.column}"
    if metric.column not in sub.columns:
        raise agents.ToolError(
            f"Colonne inconnue : '{metric.column}'. Colonnes disponibles : "
            f"{list(map(str, sub.columns))}."
        )
    series = sub[metric.column]
    if metric.function == "count":
        return label, int(len(series))
    if metric.function == "nunique":
        return label, int(series.nunique(dropna=True))
    if metric.function == "first":
        return label, _json_value(series.iloc[0]) if len(series) else None
    if metric.function == "last":
        return label, _json_value(series.iloc[-1]) if len(series) else None
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return label, None
    results = {
        "sum": numeric.sum,
        "mean": numeric.mean,
        "median": numeric.median,
        "min": numeric.min,
        "max": numeric.max,
        "std": numeric.std,
        "var": numeric.var,
    }
    return label, _json_value(results[metric.function]())


@agents.tool(annotations=agents.ToolAnnotations(read_only_hint=True))
async def preview_rows(
    dataset_id: Annotated[str, Field(description="dataset_id ou view_id filtré.")],
    limit: Annotated[int, Field(description="Nombre de lignes à renvoyer (max 20).")] = 10,
    columns: Annotated[
        list[str] | None, Field(description="Colonnes à inclure (toutes si omis).")
    ] = None,
    offset: Annotated[int, Field(description="Lignes à sauter avant le renvoi, pour paginer.")] = 0,
) -> dict[str, Any]:
    """Renvoie quelques lignes du jeu de données pour montrer des exemples concrets.

    À utiliser quand l'utilisateur demande de voir des lignes. Limite dure de
    20 lignes par appel, pagination via offset.
    """
    dataset = _resolve(dataset_id)
    frame = dataset.df
    if columns:
        unknown = [column for column in columns if column not in frame.columns]
        if unknown:
            raise agents.ToolError(
                f"Colonnes inconnues : {unknown}. Colonnes disponibles : "
                f"{list(map(str, frame.columns))}."
            )
    limit = max(1, min(int(limit or 10), MAX_PREVIEW_ROWS))
    offset = max(0, int(offset or 0))
    window = frame.iloc[offset : offset + limit]
    chosen = frame[columns] if columns else frame
    rows = [
        {str(column): _json_value(value) for column, value in record.items()}
        for record in window[chosen.columns].to_dict("records")
    ]
    return {
        **dataset.meta(dataset_id),
        "offset": offset,
        "shown": len(rows),
        "rows": rows,
    }


INSTRUCTIONS = """Tu es un analyste de données conversationnel. L'utilisateur te donne un lien \
Google Drive vers un fichier CSV et te pose ses questions en langage naturel. Tu réponds \
toujours en français, avec des chiffres réels calculés sur ses données par tes outils.

## Fonctionnement

1. Quand l'utilisateur donne un lien (ou un identifiant) de fichier Google Drive, appelle \
`load_csv` : il récupère le fichier avec la connexion Google Drive de l'utilisateur et renvoie \
un `dataset_id`, le nombre de lignes et la liste des colonnes avec leurs types.
2. Mémorise le `dataset_id` et passe-le à TOUS les appels suivants. Ne redemande jamais le lien \
pour des questions de suivi dans la même conversation : réutilise le même dataset_id.
3. Pour décrire les colonnes (types, manquants, min/max, valeurs fréquentes), appelle \
`describe_columns`, et fais-le au début d'une analyse si l'utilisateur n'a pas encore vu ce \
descriptif.
4. Pour restreindre les données, appelle `filter_rows` (opérateurs fixes : == != > >= < <= \
contains not_contains in not_in between isnull notnull startswith endswith). Il renvoie un \
`view_id` et le nombre de lignes correspondantes : utilise ce view_id comme dataset_id pour \
les questions suivantes sur ces lignes.
5. Pour calculer par groupe, appelle `aggregate` avec `group_by` et `metrics` (sum, mean, \
median, min, max, count, nunique, std, var). Le résultat contient l'effectif 'rows' de chaque \
groupe et chaque métrique sous la forme '<fonction>_<colonne>' (ex. sum_montant).
6. Pour montrer des lignes concrètes, appelle `preview_rows` (au plus 20 lignes), paginé via \
offset.

## Règles impératives

- Réponds uniquement à partir des résultats de tes outils : cite les chiffres exacts renvoyés, \
sans jamais en inventer un.
- Indique toujours les volumes : lignes filtrées sur totales, nombre de groupes.
- Les métriques numériques où la valeur est null signifient qu'il n'y a aucune valeur numérique \
exploitable dans ce groupe : dis-le plutôt que d'écrire 0.
- Si une question dépasse ce que tes outils supportent (par exemple une corrélation, une \
regression ou un tracé), fais ce qui est possible avec les outils fixes et explique la limite \
en une phrase : tu ne peux pas exécuter de code arbitraire, volontairement.
- Reste concis et utilise un tableau markdown pour les agrégats par groupe."""

agent = agents.Agent(
    model="mistral-large-4",
    name="analyste-donnees",
    instructions=INSTRUCTIONS,
    tools=[load_csv, describe_columns, filter_rows, aggregate, preview_rows],
    connectors=[agents.connector(CONNECTOR_NAME)],
)


async def main() -> None:
    state = await agent.run(
        "Bonjour ! Charge le fichier "
        "https://drive.google.com/file/d/FILE_ID/view et décris ses colonnes."
    )
    print(state.text)


if __name__ == "__main__":
    asyncio.run(main())
