"""Data Pilot — Painel de Vendas Interativo e Chat Analítico com Tool Calling."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.agent import DEFAULT_OPENROUTER_MODEL, DataPilotAgent, _is_placeholder_key
from src.data_prep import load_clean_data
from src.metrics import (
    get_available_categories,
    get_average_ticket,
    get_cancellation_rate,
    get_monthly_revenue,
    get_revenue_per_customer,
    get_top_cities,
    get_total_orders,
    get_total_revenue,
    get_unique_customers,
)
from src.tools import format_brl, format_pct

load_dotenv(override=False)

st.set_page_config(
    page_title="Data Pilot | Painel de Vendas",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.2);
            border-radius: 10px;
            padding: 14px 16px;
        }
        div[data-testid="stMetricLabel"] p {
            font-weight: 600;
            font-size: 0.9rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


EXAMPLE_QUESTIONS: list[str] = [
    "Qual é a receita total de vendas concluídas?",
    "Qual é a taxa de cancelamento geral?",
    "Qual é a receita média por cliente?",
    "Quais são as top 5 cidades que mais vendem?",
    "Qual foi a receita, pedidos e ticket médio entre 2025-01-01 e 2025-03-31?",
    "Como foi a receita mês a mês na categoria Eletrônicos?",
]


@st.cache_data(show_spinner="Carregando dados limpos de vendas...")
def get_sales_data() -> pd.DataFrame:
    """Carrega e mantém em cache o dataset limpo (`data/sales_clean.csv`)."""
    return load_clean_data()


def format_int_br(value: int) -> str:
    """Formata inteiros com separador de milhar no padrão brasileiro."""
    return f"{value:,}".replace(",", ".")


def render_sidebar(df: pd.DataFrame) -> str:
    """Renderiza a barra lateral com os dois menus principais e status do projeto."""
    with st.sidebar:
        st.title("🧭 Data Pilot")
        st.caption("Painel de vendas interativo com chat analítico orientado por ferramentas.")

        st.divider()
        menu = st.radio(
            "Navegação",
            options=["📊 Painel de Vendas", "💬 Conversa com os Dados"],
            index=0,
        )

        st.divider()
        st.subheader("Base de Dados")
        min_date = df["data"].min().strftime("%d/%m/%Y")
        max_date = df["data"].max().strftime("%d/%m/%Y")
        st.caption(f"Registros válidos: **{format_int_br(len(df))}**")
        st.caption(f"Período: **{min_date} a {max_date}**")
        st.caption(f"Categorias: **{len(get_available_categories(df))}**")

        st.divider()
        st.subheader("Configuração do Chat")
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        model = os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip() or DEFAULT_OPENROUTER_MODEL
        if _is_placeholder_key(api_key):
            st.warning("Chave `OPENROUTER_API_KEY` não configurada no `.env`.")
        else:
            st.success("OpenRouter configurado")
        st.caption(f"Modelo: `{model}`")
        st.caption("Regra de Ouro: **o Python calcula, a IA só explica.**")

    return menu


def render_sales_dashboard(df: pd.DataFrame) -> None:
    """Menu 1 — Painel de Vendas com filtro por categoria, KPIs e gráficos Plotly."""
    st.title("📊 Painel de Vendas")
    st.caption(
        "Indicadores calculados em tempo real a partir de `data/sales_clean.csv` "
        "(pedidos concluídos para métricas de receita e todos os pedidos válidos para taxa de cancelamento)."
    )

    categories = ["Todas"] + get_available_categories(df)
    filter_col, info_col = st.columns([1.2, 2.8])
    with filter_col:
        selected_category = st.selectbox("Filtrar por Categoria", options=categories, index=0)

    categoria_param = None if selected_category == "Todas" else selected_category

    # Cálculo das métricas via camada pura src/metrics.py
    receita_total = get_total_revenue(df, categoria=categoria_param)
    total_pedidos = get_total_orders(df, categoria=categoria_param)
    ticket_medio = get_average_ticket(df, categoria=categoria_param)
    clientes_unicos = get_unique_customers(df, categoria=categoria_param)
    taxa_cancelamento = get_cancellation_rate(df, categoria=categoria_param)
    receita_por_cliente = get_revenue_per_customer(df, categoria=categoria_param)

    with info_col:
        st.markdown("")
        st.info(
            f"Exibindo métricas para categoria: **{selected_category}** • "
            f"**{format_int_br(total_pedidos)}** pedidos concluídos."
        )

    # Linha 1 de KPIs
    row1 = st.columns(3)
    row1[0].metric("Receita Total", format_brl(receita_total))
    row1[1].metric("Pedidos Concluídos", format_int_br(total_pedidos))
    row1[2].metric("Ticket Médio", format_brl(ticket_medio))

    # Linha 2 de KPIs
    row2 = st.columns(3)
    row2[0].metric("Clientes Únicos", format_int_br(clientes_unicos))
    row2[1].metric("Taxa de Cancelamento", format_pct(taxa_cancelamento))
    row2[2].metric("Receita Média por Cliente", format_brl(receita_por_cliente))

    st.divider()

    # Gráficos interativos Plotly
    monthly_df = get_monthly_revenue(df, categoria=categoria_param)
    top_cities_df = get_top_cities(df, top_n=5, categoria=categoria_param)

    chart_col1, chart_col2 = st.columns([1.35, 1.0])

    with chart_col1:
        st.subheader("Receita por Mês")
        if monthly_df.empty:
            st.warning("Não há pedidos concluídos para exibir a receita mensal.")
        else:
            monthly_plot_df = monthly_df.copy()
            monthly_plot_df["receita_fmt"] = monthly_plot_df["receita"].map(format_brl)

            fig_monthly = px.bar(
                monthly_plot_df,
                x="mes",
                y="receita",
                text="receita_fmt",
                custom_data=["receita_fmt", "pedidos"],
                labels={"mes": "Mês (YYYY-MM)", "receita": "Receita (R$)"},
                color_discrete_sequence=["#2563EB"],
            )
            fig_monthly.update_traces(
                textposition="outside",
                hovertemplate=(
                    "<b>Mês:</b> %{x}<br>"
                    "<b>Receita:</b> %{customdata[0]}<br>"
                    "<b>Pedidos concluídos:</b> %{customdata[1]}"
                    "<extra></extra>"
                ),
            )
            fig_monthly.update_layout(
                xaxis_type="category",
                yaxis_title="Receita (R$)",
                xaxis_title="Mês",
                margin=dict(l=10, r=10, t=25, b=10),
                height=420,
                showlegend=False,
            )
            st.plotly_chart(fig_monthly, width="stretch")

    with chart_col2:
        st.subheader("Top 5 Cidades que Mais Vendem")
        if top_cities_df.empty:
            st.warning("Não há pedidos concluídos para exibir o ranking de cidades.")
        else:
            cities_plot_df = top_cities_df.sort_values("receita", ascending=True).copy()
            cities_plot_df["receita_fmt"] = cities_plot_df["receita"].map(format_brl)

            fig_cities = px.bar(
                cities_plot_df,
                x="receita",
                y="cidade",
                orientation="h",
                text="receita_fmt",
                custom_data=["receita_fmt", "pedidos"],
                labels={"receita": "Receita (R$)", "cidade": "Cidade"},
                color="receita",
                color_continuous_scale="Blues",
            )
            fig_cities.update_traces(
                textposition="outside",
                hovertemplate=(
                    "<b>Cidade:</b> %{y}<br>"
                    "<b>Receita:</b> %{customdata[0]}<br>"
                    "<b>Pedidos concluídos:</b> %{customdata[1]}"
                    "<extra></extra>"
                ),
            )
            fig_cities.update_layout(
                xaxis_title="Receita (R$)",
                yaxis_title="",
                coloraxis_showscale=False,
                margin=dict(l=10, r=70, t=25, b=10),
                height=420,
            )
            st.plotly_chart(fig_cities, width="stretch")

    with st.expander("📋 Inspecionar amostra dos dados limpos (`data/sales_clean.csv`)"):
        preview_df = df if categoria_param is None else df[df["categoria"] == categoria_param]
        st.dataframe(preview_df.head(50), width="stretch", hide_index=True)


def _render_tool_details(tool_calls: list[dict[str, Any]], model: str | None = None) -> None:
    """Exibe de forma discreta as ferramentas Python chamadas e os dados retornados."""
    if not tool_calls:
        return

    tool_names = ", ".join(tc["name"] for tc in tool_calls)
    label = f"🔎 Transparência: {len(tool_calls)} ferramenta(s) Python executada(s) ({tool_names})"
    with st.expander(label, expanded=False):
        if model:
            st.caption(f"Modelo utilizado: `{model}`")
        for idx, tc in enumerate(tool_calls, start=1):
            st.markdown(f"**{idx}. `{tc['name']}`**")
            col_args, col_res = st.columns(2)
            with col_args:
                st.caption("Parâmetros enviados pelo modelo")
                st.json(tc["arguments"])
            with col_res:
                st.caption("Resultado real calculado pelo Python")
                st.json(tc["result"])


def _process_chat_prompt(prompt: str, df: pd.DataFrame) -> None:
    """Envia a pergunta ao agente e salva a resposta + auditoria das ferramentas no histórico."""
    history = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state["chat_messages"]
    ]
    st.session_state["chat_messages"].append(
        {"role": "user", "content": prompt, "tool_calls": [], "model": None}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Consultando ferramentas Python e gerando resposta..."):
            agent = DataPilotAgent()
            response = agent.ask(user_message=prompt, df=df, history=history)

        st.markdown(response.answer)

        serialized_tools = [
            {"name": tc.name, "arguments": tc.arguments, "result": tc.result}
            for tc in response.tool_calls
        ]
        _render_tool_details(serialized_tools, model=response.model)

    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": response.answer,
            "tool_calls": serialized_tools,
            "model": response.model,
        }
    )


def render_chat_page(df: pd.DataFrame) -> None:
    """Menu 2 — Conversa com os Dados via tool calling direto com OpenRouter."""
    header_col, action_col = st.columns([4, 1])
    with header_col:
        st.title("💬 Conversa com os Dados")
        st.caption(
            "Faça perguntas em português sobre as vendas. O modelo escolhe a ferramenta Python certa "
            "e explica apenas os números reais calculados em tempo real."
        )
    with action_col:
        st.markdown("")
        if st.button("🗑️ Limpar conversa", width="stretch"):
            st.session_state["chat_messages"] = []
            st.rerun()

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    st.markdown("**Perguntas de exemplo:**")
    selected_example: str | None = None
    btn_cols = st.columns(3)
    for idx, question in enumerate(EXAMPLE_QUESTIONS):
        col = btn_cols[idx % 3]
        if col.button(question, key=f"example_q_{idx}", width="stretch"):
            selected_example = question

    st.divider()

    # Renderiza histórico existente
    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_tool_details(msg.get("tool_calls", []), model=msg.get("model"))

    user_input = st.chat_input("Pergunte sobre receita, cancelamentos, cidades, clientes ou períodos...")
    prompt_to_run = selected_example or user_input
    if prompt_to_run:
        _process_chat_prompt(prompt_to_run, df)


def main() -> None:
    """Ponto de entrada da aplicação Streamlit."""
    try:
        df = get_sales_data()
    except FileNotFoundError as exc:
        st.error(f"Arquivo de dados não encontrado: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Erro ao carregar os dados de vendas: {exc}")
        st.stop()

    selected_menu = render_sidebar(df)

    if selected_menu == "📊 Painel de Vendas":
        render_sales_dashboard(df)
    else:
        render_chat_page(df)


if __name__ == "__main__":
    main()
