"""Testes unitários da camada de métricas de negócio (`src/metrics.py`)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.metrics import (
    get_average_ticket,
    get_cancellation_rate,
    get_metrics_by_period,
    get_monthly_revenue,
    get_revenue_per_customer,
    get_top_cities,
    get_total_orders,
    get_total_revenue,
    get_unique_customers,
)


@pytest.fixture()
def sample_sales_df() -> pd.DataFrame:
    """Dataset controlado para validação exata de todas as métricas."""
    return pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "data": pd.Timestamp("2025-01-10"),
                "produto": "Notebook",
                "categoria": "Eletrônicos",
                "cliente_id": "CLI-1",
                "cidade": "São Paulo",
                "canal": "site",
                "quantidade": 2,
                "preco_unitario": 1000.0,
                "status": "concluido",
                "receita": 2000.0,
            },
            {
                "pedido_id": "PED-2",
                "data": pd.Timestamp("2025-01-20"),
                "produto": "Fone",
                "categoria": "Eletrônicos",
                "cliente_id": "CLI-1",
                "cidade": "São Paulo",
                "canal": "aplicativo",
                "quantidade": 1,
                "preco_unitario": 500.0,
                "status": "concluido",
                "receita": 500.0,
            },
            {
                "pedido_id": "PED-3",
                "data": pd.Timestamp("2025-02-05"),
                "produto": "Mouse",
                "categoria": "Acessórios",
                "cliente_id": "CLI-2",
                "cidade": "Recife",
                "canal": "marketplace",
                "quantidade": 3,
                "preco_unitario": 100.0,
                "status": "concluido",
                "receita": 300.0,
            },
            {
                "pedido_id": "PED-4",
                "data": pd.Timestamp("2025-02-18"),
                "produto": "Teclado",
                "categoria": "Acessórios",
                "cliente_id": "CLI-3",
                "cidade": "Curitiba",
                "canal": "loja física",
                "quantidade": 2,
                "preco_unitario": 250.0,
                "status": "concluido",
                "receita": 500.0,
            },
            {
                "pedido_id": "PED-5",
                "data": pd.Timestamp("2025-03-01"),
                "produto": "Notebook",
                "categoria": "Eletrônicos",
                "cliente_id": "CLI-4",
                "cidade": "Manaus",
                "canal": "site",
                "quantidade": 1,
                "preco_unitario": 4000.0,
                "status": "cancelado",
                "receita": 4000.0,
            },
        ]
    )


def test_core_kpis_overall_and_by_category(sample_sales_df: pd.DataFrame) -> None:
    # Geral (apenas concluídos: PED-1, PED-2, PED-3, PED-4 -> receita = 3300.0, 4 pedidos, 3 clientes)
    assert get_total_revenue(sample_sales_df) == pytest.approx(3300.0)
    assert get_total_orders(sample_sales_df) == 4
    assert get_average_ticket(sample_sales_df) == pytest.approx(825.0)
    assert get_unique_customers(sample_sales_df) == 3
    assert get_revenue_per_customer(sample_sales_df) == pytest.approx(1100.0)
    # Taxa de cancelamento usa todos os 5 pedidos válidos: 1 / 5 = 20.0%
    assert get_cancellation_rate(sample_sales_df) == pytest.approx(20.0)

    # Filtro por categoria (tolerante a acento e caixa)
    assert get_total_revenue(sample_sales_df, categoria="Eletrônicos") == pytest.approx(2500.0)
    assert get_total_revenue(sample_sales_df, categoria="eletronicos") == pytest.approx(2500.0)
    assert get_total_orders(sample_sales_df, categoria="Eletrônicos") == 2
    assert get_average_ticket(sample_sales_df, categoria="Eletrônicos") == pytest.approx(1250.0)
    assert get_unique_customers(sample_sales_df, categoria="Eletrônicos") == 1
    assert get_revenue_per_customer(sample_sales_df, categoria="Eletrônicos") == pytest.approx(2500.0)
    # Em Eletrônicos: 2 concluídos + 1 cancelado = 33.33%
    assert get_cancellation_rate(sample_sales_df, categoria="Eletrônicos") == pytest.approx(33.33)

    # Categoria 'Todas' equivale a sem filtro; categoria inexistente retorna 0
    assert get_total_revenue(sample_sales_df, categoria="Todas") == pytest.approx(3300.0)
    assert get_total_revenue(sample_sales_df, categoria="Inexistente") == 0.0
    assert get_average_ticket(sample_sales_df, categoria="Inexistente") == 0.0
    assert get_revenue_per_customer(sample_sales_df, categoria="Inexistente") == 0.0


def test_get_monthly_revenue(sample_sales_df: pd.DataFrame) -> None:
    monthly = get_monthly_revenue(sample_sales_df)
    assert list(monthly["mes"]) == ["2025-01", "2025-02"]
    assert list(monthly["receita"]) == [2500.0, 800.0]
    assert list(monthly["pedidos"]) == [2, 2]


def test_get_top_cities(sample_sales_df: pd.DataFrame) -> None:
    top2 = get_top_cities(sample_sales_df, top_n=2)
    assert list(top2["cidade"]) == ["São Paulo", "Curitiba"]
    assert list(top2["receita"]) == [2500.0, 500.0]
    assert list(top2["pedidos"]) == [2, 1]

    with pytest.raises(ValueError):
        get_top_cities(sample_sales_df, top_n=0)


def test_get_metrics_by_period(sample_sales_df: pd.DataFrame) -> None:
    jan_metrics = get_metrics_by_period(sample_sales_df, "2025-01-01", "2025-01-31")
    assert jan_metrics["receita_total"] == pytest.approx(2500.0)
    assert jan_metrics["total_pedidos"] == 2
    assert jan_metrics["ticket_medio"] == pytest.approx(1250.0)
    assert jan_metrics["clientes_unicos"] == 1
    assert jan_metrics["taxa_cancelamento"] == pytest.approx(0.0)

    q1_acessorios = get_metrics_by_period(
        sample_sales_df, "2025-01-01", "2025-03-31", categoria="Acessórios"
    )
    assert q1_acessorios["receita_total"] == pytest.approx(800.0)
    assert q1_acessorios["total_pedidos"] == 2
    assert q1_acessorios["ticket_medio"] == pytest.approx(400.0)

    with pytest.raises(ValueError):
        get_metrics_by_period(sample_sales_df, "01-01-2025", "2025-01-31")

    with pytest.raises(ValueError):
        get_metrics_by_period(sample_sales_df, "2025-03-31", "2025-01-01")
