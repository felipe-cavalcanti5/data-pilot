"""Testes do roteador de ferramentas (`src/tools.py`) e do agente (`src/agent.py`)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.agent import DataPilotAgent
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
from src.tools import TOOL_REGISTRY, TOOLS_SCHEMA, execute_tool


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "data": pd.Timestamp("2025-01-15"),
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
                "data": pd.Timestamp("2025-02-10"),
                "produto": "Mouse",
                "categoria": "Acessórios",
                "cliente_id": "CLI-2",
                "cidade": "Recife",
                "canal": "aplicativo",
                "quantidade": 4,
                "preco_unitario": 150.0,
                "status": "concluido",
                "receita": 600.0,
            },
            {
                "pedido_id": "PED-3",
                "data": pd.Timestamp("2025-02-20"),
                "produto": "Teclado",
                "categoria": "Acessórios",
                "cliente_id": "CLI-3",
                "cidade": "Manaus",
                "canal": "site",
                "quantidade": 1,
                "preco_unitario": 300.0,
                "status": "cancelado",
                "receita": 300.0,
            },
        ]
    )


def test_schema_and_registry_are_in_sync() -> None:
    schema_names = {item["function"]["name"] for item in TOOLS_SCHEMA}
    registry_names = set(TOOL_REGISTRY.keys())
    assert schema_names == registry_names
    assert len(schema_names) == 9


def test_execute_tool_matches_metrics_100_percent(sample_df: pd.DataFrame) -> None:
    assert execute_tool("get_total_revenue", {}, sample_df)["valor"] == get_total_revenue(sample_df)
    assert execute_tool("get_total_orders", None, sample_df)["valor"] == get_total_orders(sample_df)
    assert execute_tool("get_average_ticket", "{}", sample_df)["valor"] == get_average_ticket(sample_df)
    assert execute_tool("get_unique_customers", {}, sample_df)["valor"] == get_unique_customers(sample_df)
    assert execute_tool("get_cancellation_rate", {}, sample_df)["valor"] == get_cancellation_rate(sample_df)
    assert execute_tool("get_revenue_per_customer", {}, sample_df)["valor"] == get_revenue_per_customer(sample_df)

    monthly_res = execute_tool("get_monthly_revenue", {}, sample_df)
    expected_monthly = get_monthly_revenue(sample_df)
    assert monthly_res["total_meses"] == len(expected_monthly)
    assert [r["mes"] for r in monthly_res["dados"]] == list(expected_monthly["mes"])

    cities_res = execute_tool("get_top_cities", json.dumps({"top_n": 2}), sample_df)
    expected_cities = get_top_cities(sample_df, top_n=2)
    assert [r["cidade"] for r in cities_res["ranking"]] == list(expected_cities["cidade"])

    period_res = execute_tool(
        "get_metrics_by_period",
        {"data_inicio": "2025-01-01", "data_fim": "2025-01-31"},
        sample_df,
    )
    expected_period = get_metrics_by_period(sample_df, "2025-01-01", "2025-01-31")
    assert period_res["receita_total"] == expected_period["receita_total"]
    assert period_res["total_pedidos"] == expected_period["total_pedidos"]
    assert period_res["ticket_medio"] == expected_period["ticket_medio"]


def test_execute_tool_rejects_unknown_name_and_invalid_json(sample_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Ferramenta desconhecida"):
        execute_tool("ferramenta_inexistente", {}, sample_df)

    with pytest.raises(ValueError, match="JSON inválidos"):
        execute_tool("get_total_revenue", "{json-quebrado", sample_df)


def test_agent_handles_missing_api_key_gracefully(sample_df: pd.DataFrame) -> None:
    agent = DataPilotAgent(api_key="sua_chave_aqui", model="openrouter/free")
    response = agent.ask("Qual a receita total?", sample_df)
    assert response.error == "missing_api_key"
    assert "OPENROUTER_API_KEY" in response.answer
    assert response.tool_calls == []


def test_agent_executes_tool_calling_cycle_with_mock_client(sample_df: pd.DataFrame) -> None:
    captured_messages: list[list[dict]] = []

    class FakeCompletions:
        def __init__(self) -> None:
            self.call_count = 0

        def create(self, **kwargs):
            captured_messages.append(list(kwargs["messages"]))
            self.call_count += 1
            if self.call_count == 1:
                tool_call = SimpleNamespace(
                    id="call_001",
                    function=SimpleNamespace(
                        name="get_total_revenue",
                        arguments=json.dumps({"categoria": "Eletrônicos"}),
                    ),
                )
                msg = SimpleNamespace(content=None, tool_calls=[tool_call])
                return SimpleNamespace(
                    model="openrouter/mock-model",
                    choices=[SimpleNamespace(message=msg)],
                )

            msg = SimpleNamespace(
                content="A receita total concluída da categoria Eletrônicos foi de R$ 2.000,00.",
                tool_calls=None,
            )
            return SimpleNamespace(
                model="openrouter/mock-model",
                choices=[SimpleNamespace(message=msg)],
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    agent = DataPilotAgent(api_key="fake-key", model="openrouter/free", client=fake_client)

    response = agent.ask("Qual a receita de Eletrônicos?", sample_df)

    assert response.error is None
    assert "2.000,00" in response.answer
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "get_total_revenue"
    assert response.tool_calls[0].result["valor"] == pytest.approx(2000.0)
    # Confirma que a mensagem role="tool" foi enviada ao modelo na segunda rodada
    second_round_roles = [m["role"] for m in captured_messages[1]]
    assert "tool" in second_round_roles
