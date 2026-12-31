"""Camada pura de cálculo de métricas de negócio do Data Pilot.

Regra de Ouro: todo número exibido no painel ou no chat é calculado aqui em Python.
"""

from __future__ import annotations

import unicodedata
from typing import Any, Optional

import pandas as pd

COMPLETED_STATUS = "concluido"
CANCELLED_STATUS = "cancelado"


def _normalize_text(value: str) -> str:
    """Normaliza string para comparação tolerante a maiúsculas, espaços e acentos."""
    collapsed = " ".join(str(value).strip().split())
    normalized = unicodedata.normalize("NFKD", collapsed)
    return normalized.encode("ascii", "ignore").decode("ascii").lower()


def _filter_by_category(df: pd.DataFrame, categoria: Optional[str] = None) -> pd.DataFrame:
    """Filtra o DataFrame por categoria (opcional, ignorando None, vazio ou 'Todas')."""
    if categoria is None:
        return df

    normalized_target = _normalize_text(categoria)
    if not normalized_target or normalized_target in {"todas", "todos", "all"}:
        return df

    normalized_series = df["categoria"].astype(str).map(_normalize_text)
    return df[normalized_series == normalized_target]


def _completed_orders(df: pd.DataFrame, categoria: Optional[str] = None) -> pd.DataFrame:
    """Retorna apenas pedidos concluídos, com filtro opcional de categoria."""
    filtered = _filter_by_category(df, categoria)
    normalized_status = filtered["status"].astype(str).map(_normalize_text)
    return filtered[normalized_status == COMPLETED_STATUS]


def get_available_categories(df: pd.DataFrame) -> list[str]:
    """Lista ordenada das categorias disponíveis no conjunto de dados."""
    if df.empty or "categoria" not in df.columns:
        return []
    return sorted(df["categoria"].dropna().astype(str).unique().tolist())


def get_total_revenue(df: pd.DataFrame, categoria: Optional[str] = None) -> float:
    """Calcula a receita total considerando apenas pedidos concluídos."""
    completed = _completed_orders(df, categoria)
    if completed.empty:
        return 0.0
    return round(float(completed["receita"].sum()), 2)


def get_total_orders(df: pd.DataFrame, categoria: Optional[str] = None) -> int:
    """Calcula o total de pedidos concluídos."""
    completed = _completed_orders(df, categoria)
    return int(len(completed))


def get_average_ticket(df: pd.DataFrame, categoria: Optional[str] = None) -> float:
    """Calcula o ticket médio (receita total / total de pedidos concluídos)."""
    total_orders = get_total_orders(df, categoria)
    if total_orders == 0:
        return 0.0
    total_revenue = get_total_revenue(df, categoria)
    return round(total_revenue / total_orders, 2)


def get_unique_customers(df: pd.DataFrame, categoria: Optional[str] = None) -> int:
    """Calcula a quantidade de clientes únicos com pedidos concluídos."""
    completed = _completed_orders(df, categoria)
    if completed.empty:
        return 0
    return int(completed["cliente_id"].nunique())


def get_cancellation_rate(df: pd.DataFrame, categoria: Optional[str] = None) -> float:
    """Calcula a taxa de cancelamento (%) sobre todos os pedidos válidos."""
    filtered = _filter_by_category(df, categoria)
    total_valid = len(filtered)
    if total_valid == 0:
        return 0.0
    normalized_status = filtered["status"].astype(str).map(_normalize_text)
    cancelled_count = int((normalized_status == CANCELLED_STATUS).sum())
    return round((cancelled_count / total_valid) * 100.0, 2)


def get_monthly_revenue(df: pd.DataFrame, categoria: Optional[str] = None) -> pd.DataFrame:
    """Calcula a receita agrupada por mês (`YYYY-MM`) para pedidos concluídos."""
    completed = _completed_orders(df, categoria)
    if completed.empty:
        return pd.DataFrame(columns=["mes", "receita", "pedidos"])

    dates = pd.to_datetime(completed["data"], errors="coerce")
    monthly = (
        completed.assign(mes=dates.dt.strftime("%Y-%m"))
        .groupby("mes", as_index=False)
        .agg(
            receita=("receita", "sum"),
            pedidos=("pedido_id", "count"),
        )
        .sort_values("mes", ascending=True)
        .reset_index(drop=True)
    )
    monthly["receita"] = monthly["receita"].round(2).astype(float)
    monthly["pedidos"] = monthly["pedidos"].astype(int)
    return monthly


def get_revenue_per_customer(df: pd.DataFrame, categoria: Optional[str] = None) -> float:
    """Calcula a receita média por cliente único (pedidos concluídos)."""
    unique_customers = get_unique_customers(df, categoria)
    if unique_customers == 0:
        return 0.0
    total_revenue = get_total_revenue(df, categoria)
    return round(total_revenue / unique_customers, 2)


def get_top_cities(
    df: pd.DataFrame,
    top_n: int = 5,
    categoria: Optional[str] = None,
) -> pd.DataFrame:
    """Retorna o ranking das top N cidades que mais vendem em receita (pedidos concluídos)."""
    if top_n <= 0:
        raise ValueError("O parâmetro 'top_n' deve ser um inteiro maior que zero.")

    completed = _completed_orders(df, categoria)
    if completed.empty:
        return pd.DataFrame(columns=["cidade", "receita", "pedidos"])

    ranking = (
        completed.groupby("cidade", as_index=False)
        .agg(
            receita=("receita", "sum"),
            pedidos=("pedido_id", "count"),
        )
        .sort_values(by=["receita", "cidade"], ascending=[False, True])
        .head(int(top_n))
        .reset_index(drop=True)
    )
    ranking["receita"] = ranking["receita"].round(2).astype(float)
    ranking["pedidos"] = ranking["pedidos"].astype(int)
    return ranking


def get_metrics_by_period(
    df: pd.DataFrame,
    data_inicio: str,
    data_fim: str,
    categoria: Optional[str] = None,
) -> dict[str, Any]:
    """Calcula receita, pedidos e ticket médio filtrados por intervalo de datas (`YYYY-MM-DD`)."""
    try:
        start_dt = pd.to_datetime(data_inicio, format="%Y-%m-%d", errors="raise")
        end_dt = pd.to_datetime(data_fim, format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "Formato de data inválido. Informe 'data_inicio' e 'data_fim' no formato YYYY-MM-DD."
        ) from exc

    if start_dt > end_dt:
        raise ValueError("A data inicial ('data_inicio') não pode ser posterior à data final ('data_fim').")

    dates = pd.to_datetime(df["data"], errors="coerce")
    period_df = df[(dates >= start_dt) & (dates <= end_dt)]

    receita_total = get_total_revenue(period_df, categoria=categoria)
    total_pedidos = get_total_orders(period_df, categoria=categoria)
    ticket_medio = get_average_ticket(period_df, categoria=categoria)
    clientes_unicos = get_unique_customers(period_df, categoria=categoria)
    taxa_cancelamento = get_cancellation_rate(period_df, categoria=categoria)

    return {
        "data_inicio": start_dt.strftime("%Y-%m-%d"),
        "data_fim": end_dt.strftime("%Y-%m-%d"),
        "categoria": categoria if categoria and _normalize_text(categoria) not in {"todas", "todos", "all"} else "Todas",
        "receita_total": receita_total,
        "total_pedidos": total_pedidos,
        "ticket_medio": ticket_medio,
        "clientes_unicos": clientes_unicos,
        "taxa_cancelamento": taxa_cancelamento,
    }
