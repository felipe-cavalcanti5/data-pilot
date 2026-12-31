"""Definições JSON Schema das ferramentas (tool calling) e roteador Python."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

import pandas as pd

from src.metrics import (
    get_available_categories,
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


def format_brl(value: float) -> str:
    """Formata um valor numérico no padrão monetário brasileiro (R$ 1.234,56)."""
    formatted = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {formatted}"


def format_pct(value: float) -> str:
    """Formata um percentual no padrão brasileiro (12,34%)."""
    return f"{value:.2f}%".replace(".", ",")


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_total_revenue",
            "description": (
                "Calcula a receita total de vendas (apenas pedidos concluídos). "
                "Use quando o usuário perguntar sobre faturamento, receita total ou valor total vendido, "
                "geral ou de uma categoria específica."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": (
                            "Nome opcional da categoria de produto para filtrar "
                            "(ex.: 'Eletrônicos', 'Acessórios', 'Casa Inteligente', 'Móveis', 'Utilidades'). "
                            "Omita para considerar todas as categorias."
                        ),
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_total_orders",
            "description": (
                "Retorna a quantidade total de pedidos concluídos. "
                "Use quando o usuário perguntar quantos pedidos ou vendas foram concluídos, "
                "no geral ou em uma categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar os pedidos.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_average_ticket",
            "description": (
                "Calcula o ticket médio por pedido concluído (receita total dividida pelo total de pedidos concluídos). "
                "Use quando o usuário perguntar sobre ticket médio ou valor médio por pedido."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar o ticket médio.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_unique_customers",
            "description": (
                "Retorna o número de clientes únicos com pedidos concluídos. "
                "Use quando o usuário perguntar quantos clientes diferentes compraram."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar os clientes.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cancellation_rate",
            "description": (
                "Calcula a taxa de cancelamento (%) considerando todos os pedidos válidos "
                "(concluídos e cancelados). Use para perguntas sobre cancelamentos ou taxa de cancelamento."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar a taxa de cancelamento.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_monthly_revenue",
            "description": (
                "Retorna a série histórica da receita total e quantidade de pedidos concluídos agrupados por mês (YYYY-MM). "
                "Use para perguntas sobre evolução mensal, melhor/pior mês, sazonalidade ou comparação entre meses."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar a receita mensal.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_revenue_per_customer",
            "description": (
                "Calcula a receita média por cliente único (receita total dividida por clientes únicos em pedidos concluídos). "
                "Use quando o usuário perguntar quanto cada cliente gasta em média ou receita média por cliente."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar a receita por cliente.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_cities",
            "description": (
                "Retorna o ranking das cidades que mais vendem em receita (pedidos concluídos), "
                "com receita e número de pedidos por cidade. Use para perguntas sobre top cidades, "
                "cidade líder em vendas ou ranking geográfico."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "integer",
                        "description": "Quantidade de cidades no ranking (padrão: 5).",
                        "minimum": 1,
                        "maximum": 50,
                    },
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar o ranking de cidades.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_metrics_by_period",
            "description": (
                "Calcula receita total, total de pedidos concluídos, ticket médio, clientes únicos e taxa de cancelamento "
                "dentro de um intervalo específico de datas (inclusive). "
                "Use sempre que o usuário especificar um período, trimestre, semestre, mês específico com datas ou intervalo de datas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "data_inicio": {
                        "type": "string",
                        "description": "Data inicial no formato YYYY-MM-DD (ex.: '2025-01-01').",
                    },
                    "data_fim": {
                        "type": "string",
                        "description": "Data final no formato YYYY-MM-DD (ex.: '2025-03-31').",
                    },
                    "categoria": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar o período.",
                    },
                },
                "required": ["data_inicio", "data_fim"],
                "additionalProperties": False,
            },
        },
    },
]


def _tool_total_revenue(df: pd.DataFrame, categoria: Optional[str] = None) -> dict[str, Any]:
    val = get_total_revenue(df, categoria=categoria)
    return {
        "metrica": "receita_total",
        "categoria": categoria or "Todas",
        "valor": val,
        "valor_formatado": format_brl(val),
        "unidade": "BRL",
    }


def _tool_total_orders(df: pd.DataFrame, categoria: Optional[str] = None) -> dict[str, Any]:
    val = get_total_orders(df, categoria=categoria)
    return {
        "metrica": "total_pedidos_concluidos",
        "categoria": categoria or "Todas",
        "valor": val,
        "unidade": "pedidos",
    }


def _tool_average_ticket(df: pd.DataFrame, categoria: Optional[str] = None) -> dict[str, Any]:
    val = get_average_ticket(df, categoria=categoria)
    return {
        "metrica": "ticket_medio",
        "categoria": categoria or "Todas",
        "valor": val,
        "valor_formatado": format_brl(val),
        "unidade": "BRL",
    }


def _tool_unique_customers(df: pd.DataFrame, categoria: Optional[str] = None) -> dict[str, Any]:
    val = get_unique_customers(df, categoria=categoria)
    return {
        "metrica": "clientes_unicos",
        "categoria": categoria or "Todas",
        "valor": val,
        "unidade": "clientes",
    }


def _tool_cancellation_rate(df: pd.DataFrame, categoria: Optional[str] = None) -> dict[str, Any]:
    val = get_cancellation_rate(df, categoria=categoria)
    return {
        "metrica": "taxa_cancelamento",
        "categoria": categoria or "Todas",
        "valor": val,
        "valor_formatado": format_pct(val),
        "unidade": "%",
    }


def _tool_monthly_revenue(df: pd.DataFrame, categoria: Optional[str] = None) -> dict[str, Any]:
    monthly_df = get_monthly_revenue(df, categoria=categoria)
    records = [
        {
            "mes": str(row["mes"]),
            "receita": round(float(row["receita"]), 2),
            "receita_formatada": format_brl(float(row["receita"])),
            "pedidos": int(row["pedidos"]),
        }
        for _, row in monthly_df.iterrows()
    ]
    return {
        "metrica": "receita_mensal",
        "categoria": categoria or "Todas",
        "total_meses": len(records),
        "dados": records,
    }


def _tool_revenue_per_customer(df: pd.DataFrame, categoria: Optional[str] = None) -> dict[str, Any]:
    val = get_revenue_per_customer(df, categoria=categoria)
    return {
        "metrica": "receita_media_por_cliente",
        "categoria": categoria or "Todas",
        "valor": val,
        "valor_formatado": format_brl(val),
        "unidade": "BRL",
    }


def _tool_top_cities(
    df: pd.DataFrame,
    top_n: int = 5,
    categoria: Optional[str] = None,
) -> dict[str, Any]:
    ranking_df = get_top_cities(df, top_n=int(top_n), categoria=categoria)
    records = [
        {
            "posicao": idx + 1,
            "cidade": str(row["cidade"]),
            "receita": round(float(row["receita"]), 2),
            "receita_formatada": format_brl(float(row["receita"])),
            "pedidos": int(row["pedidos"]),
        }
        for idx, (_, row) in enumerate(ranking_df.iterrows())
    ]
    return {
        "metrica": "top_cidades",
        "top_n": int(top_n),
        "categoria": categoria or "Todas",
        "ranking": records,
    }


def _tool_metrics_by_period(
    df: pd.DataFrame,
    data_inicio: str,
    data_fim: str,
    categoria: Optional[str] = None,
) -> dict[str, Any]:
    metrics = get_metrics_by_period(
        df,
        data_inicio=data_inicio,
        data_fim=data_fim,
        categoria=categoria,
    )
    return {
        "metrica": "metricas_por_periodo",
        "data_inicio": metrics["data_inicio"],
        "data_fim": metrics["data_fim"],
        "categoria": metrics["categoria"],
        "receita_total": metrics["receita_total"],
        "receita_total_formatada": format_brl(metrics["receita_total"]),
        "total_pedidos": metrics["total_pedidos"],
        "ticket_medio": metrics["ticket_medio"],
        "ticket_medio_formatado": format_brl(metrics["ticket_medio"]),
        "clientes_unicos": metrics["clientes_unicos"],
        "taxa_cancelamento": metrics["taxa_cancelamento"],
        "taxa_cancelamento_formatada": format_pct(metrics["taxa_cancelamento"]),
    }


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "get_total_revenue": _tool_total_revenue,
    "get_total_orders": _tool_total_orders,
    "get_average_ticket": _tool_average_ticket,
    "get_unique_customers": _tool_unique_customers,
    "get_cancellation_rate": _tool_cancellation_rate,
    "get_monthly_revenue": _tool_monthly_revenue,
    "get_revenue_per_customer": _tool_revenue_per_customer,
    "get_top_cities": _tool_top_cities,
    "get_metrics_by_period": _tool_metrics_by_period,
}


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any] | str | None,
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Despacha e executa a ferramenta Python correspondente ao nome retornado pelo modelo."""
    if tool_name not in TOOL_REGISTRY:
        available = ", ".join(sorted(TOOL_REGISTRY.keys()))
        raise ValueError(f"Ferramenta desconhecida: '{tool_name}'. Disponíveis: {available}")

    if arguments is None or arguments == "":
        parsed_args: dict[str, Any] = {}
    elif isinstance(arguments, str):
        try:
            parsed_args = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Argumentos JSON inválidos para '{tool_name}': {arguments}") from exc
    elif isinstance(arguments, dict):
        parsed_args = dict(arguments)
    else:
        raise TypeError(f"Tipo de argumentos inválido para '{tool_name}': {type(arguments).__name__}")

    if not isinstance(parsed_args, dict):
        raise ValueError(f"Os argumentos de '{tool_name}' devem ser um objeto JSON.")

    # Remove chaves com valor None para usar os valores padrão das funções
    clean_args = {k: v for k, v in parsed_args.items() if v is not None}

    func = TOOL_REGISTRY[tool_name]
    result = func(df, **clean_args)

    # Ajuda o modelo a orientar o usuário caso a categoria filtrada não exista
    if clean_args.get("categoria"):
        is_empty_result = (
            result.get("valor") == 0
            or result.get("valor") == 0.0
            or result.get("total_meses") == 0
            or result.get("ranking") == []
            or result.get("total_pedidos") == 0
        )
        if is_empty_result:
            result["categorias_disponiveis"] = get_available_categories(df)

    return result
