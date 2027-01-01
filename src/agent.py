"""Agente analítico do Data Pilot com tool calling direto via OpenRouter (sem frameworks)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from src.metrics import get_available_categories
from src.tools import TOOLS_SCHEMA, execute_tool

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"
DEFAULT_TIMEOUT_SECONDS = 45.0
MAX_TOOL_ROUNDS = 5


@dataclass
class ToolExecutionRecord:
    """Registro estruturado de uma chamada de ferramenta executada pelo Python."""

    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AgentResponse:
    """Resposta retornada pelo agente para a interface."""

    answer: str
    tool_calls: list[ToolExecutionRecord] = field(default_factory=list)
    model: str = DEFAULT_OPENROUTER_MODEL
    error: Optional[str] = None


def build_system_prompt(df: pd.DataFrame) -> str:
    """Constrói o system prompt com a Regra de Ouro e metadados de filtro do dataset."""
    categories = get_available_categories(df)
    categories_text = ", ".join(categories) if categories else "Nenhuma disponível"

    if not df.empty and "data" in df.columns:
        dates = pd.to_datetime(df["data"], errors="coerce").dropna()
        if not dates.empty:
            period_text = f"{dates.min().strftime('%Y-%m-%d')} até {dates.max().strftime('%Y-%m-%d')}"
        else:
            period_text = "não disponível"
    else:
        period_text = "não disponível"

    return (
        "Você é o Data Pilot, um assistente analítico de vendas que responde sempre em português do Brasil.\n\n"
        "REGRA DE OURO (OBRIGATÓRIA):\n"
        "- O Python calcula, você só explica.\n"
        "- NUNCA invente, estime, arredonde por conta própria ou calcule números de cabeça.\n"
        "- Para QUALQUER pergunta sobre receita, pedidos, ticket médio, clientes, taxa de cancelamento, "
        "receita média por cliente, receita mensal, ranking de cidades ou resultados por período, "
        "você DEVE chamar a(s) ferramenta(s) Python apropriada(s) antes de responder.\n"
        "- Use EXCLUSIVAMENTE os números retornados pelas ferramentas.\n"
        "- Se o usuário pedir uma análise que não está coberta por nenhuma ferramenta disponível, "
        "explique educadamente essa limitação e informe quais análises você consegue fazer, sem inventar números.\n\n"
        "FORMATAÇÃO E ESTILO:\n"
        "- Responda de forma clara, objetiva e executiva em português do Brasil.\n"
        "- Apresente valores monetários no padrão brasileiro (ex.: R$ 12.345,67) e percentuais com vírgula (ex.: 41,00%), "
        "mantendo fidelidade exata aos valores retornados pelo Python.\n"
        "- Quando útil, organize listas ou rankings em tópicos ou tabela curta.\n\n"
        "METADADOS DO DATASET PARA FILTROS:\n"
        f"- Categorias disponíveis: {categories_text}\n"
        f"- Período coberto nos dados: {period_text}\n"
        "- Sempre informe datas no formato YYYY-MM-DD ao chamar `get_metrics_by_period`.\n"
        "- Observação de negócio: métricas de receita, pedidos, ticket médio, clientes únicos, receita por cliente "
        "e ranking de cidades consideram apenas pedidos concluídos; a taxa de cancelamento considera todos os pedidos válidos."
    )


def _is_placeholder_key(api_key: Optional[str]) -> bool:
    if not api_key:
        return True
    cleaned = api_key.strip()
    return cleaned == "" or cleaned.lower() in {"sua_chave_aqui", "your_api_key_here", "sk-or-v1-..."}


class DataPilotAgent:
    """Gerencia a comunicação direta com o OpenRouter e o ciclo de tool calling."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: str = OPENROUTER_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: Optional[OpenAI] = None,
    ) -> None:
        load_dotenv(override=False)
        self.api_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        self.model = (
            model
            if model is not None
            else os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip() or DEFAULT_OPENROUTER_MODEL
        )
        self.base_url = base_url
        self.timeout = timeout
        self._injected_client = client

    def _get_client(self) -> OpenAI:
        if self._injected_client is not None:
            return self._injected_client
        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
            default_headers={
                "HTTP-Referer": "https://github.com/data-pilot",
                "X-Title": "Data Pilot",
            },
        )

    def _format_api_error(self, exc: Exception) -> AgentResponse:
        """Traduz erros de API em orientações claras sem travar o app nem inventar dados."""
        raw_message = str(exc)
        lower_msg = raw_message.lower()

        if isinstance(exc, AuthenticationError):
            return AgentResponse(
                answer=(
                    "⚠️ **Chave de API inválida ou não autorizada no OpenRouter (401).**\n\n"
                    "Verifique se `OPENROUTER_API_KEY` no arquivo `.env` está correta e ativa em "
                    "[openrouter.ai/keys](https://openrouter.ai/keys), e reinicie o aplicativo."
                ),
                model=self.model,
                error="authentication_error",
            )

        if isinstance(exc, RateLimitError):
            return AgentResponse(
                answer=(
                    "⏳ **Limite de requisições atingido no OpenRouter (429).**\n\n"
                    "Os modelos gratuitos possuem limite temporário de uso. Aguarde alguns segundos e tente novamente, "
                    "ou configure outro modelo em `OPENROUTER_MODEL` no arquivo `.env`."
                ),
                model=self.model,
                error="rate_limit",
            )

        if isinstance(exc, APITimeoutError):
            return AgentResponse(
                answer=(
                    "⏱️ **Tempo limite excedido ao consultar o OpenRouter.**\n\n"
                    "O modelo demorou mais do que o esperado para responder. Tente enviar a pergunta novamente "
                    "ou teste outro modelo em `OPENROUTER_MODEL` no arquivo `.env`."
                ),
                model=self.model,
                error="timeout",
            )

        if isinstance(exc, APIConnectionError):
            return AgentResponse(
                answer=(
                    "🌐 **Não foi possível conectar ao OpenRouter.**\n\n"
                    "Verifique sua conexão com a internet ou firewall e tente novamente."
                ),
                model=self.model,
                error="connection_error",
            )

        if isinstance(exc, (BadRequestError, APIStatusError)):
            if "data policy" in lower_msg or "privacy" in lower_msg:
                return AgentResponse(
                    answer=(
                        "🔒 **Política de privacidade do OpenRouter bloqueou provedores gratuitos (404).**\n\n"
                        "Acesse **Settings → Privacy** em [openrouter.ai/settings/privacy](https://openrouter.ai/settings/privacy), "
                        "habilite o uso de provedores gratuitos que podem registrar prompts (lembrando de não enviar dados "
                        "sensíveis nos testes) e tente novamente."
                    ),
                    model=self.model,
                    error="data_policy_error",
                )

            tool_unsupported_hints = (
                "tool",
                "function",
                "no endpoints found",
                "does not support",
                "unsupported",
            )
            if any(hint in lower_msg for hint in tool_unsupported_hints):
                return AgentResponse(
                    answer=(
                        "🛠️ **O modelo configurado não suportou *tool calling* nesta requisição.**\n\n"
                        f"Modelo atual: `{self.model}`.\n\n"
                        "Tente novamente ou defina uma alternativa `:free` com suporte a ferramentas no `.env`, como "
                        "`google/gemma-4-26b-a4b-it:free`, `google/gemma-4-31b-it:free`, "
                        "`nvidia/nemotron-3.5-lightning:free` ou `z-ai/glm-5.3:free`."
                    ),
                    model=self.model,
                    error="tool_calling_unsupported",
                )

            return AgentResponse(
                answer=(
                    "⚠️ **O OpenRouter retornou um erro ao processar sua pergunta.**\n\n"
                    f"Detalhes técnicos: `{raw_message}`\n\n"
                    "Tente novamente em instantes ou revise `OPENROUTER_MODEL` no arquivo `.env`."
                ),
                model=self.model,
                error="api_status_error",
            )

        return AgentResponse(
            answer=(
                "⚠️ **Ocorreu um erro inesperado ao consultar o assistente.**\n\n"
                f"Detalhes técnicos: `{raw_message}`\n\n"
                "Nenhum número foi estimado. Verifique a configuração do `.env` e tente novamente."
            ),
            model=self.model,
            error="unexpected_error",
        )

    def ask(
        self,
        user_message: str,
        df: pd.DataFrame,
        history: Optional[list[dict[str, str]]] = None,
    ) -> AgentResponse:
        """Processa uma pergunta do usuário executando o ciclo completo de tool calling."""
        if not user_message or not user_message.strip():
            return AgentResponse(
                answer="Digite uma pergunta sobre os dados de vendas para começar.",
                model=self.model,
            )

        if self._injected_client is None and _is_placeholder_key(self.api_key):
            return AgentResponse(
                answer=(
                    "🔑 **Chave `OPENROUTER_API_KEY` não configurada.**\n\n"
                    "Para usar o chat analítico:\n"
                    "1. Copie `.env.example` para `.env` na raiz do projeto.\n"
                    "2. Gere uma chave gratuita em [openrouter.ai/keys](https://openrouter.ai/keys).\n"
                    "3. Preencha `OPENROUTER_API_KEY=sk-or-v1-...` no arquivo `.env`.\n"
                    "4. Reinicie o Streamlit (`streamlit run app.py`).\n\n"
                    "Enquanto isso, você pode explorar todas as métricas e gráficos no **Painel de Vendas**."
                ),
                model=self.model,
                error="missing_api_key",
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(df)}
        ]

        if history:
            for item in history[-10:]:
                role = item.get("role")
                content = item.get("content")
                if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_message.strip()})

        client = self._get_client()
        tool_records: list[ToolExecutionRecord] = []
        used_model = self.model

        try:
            for _ in range(MAX_TOOL_ROUNDS):
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    tool_choice="auto",
                    temperature=0.1,
                )

                if getattr(response, "model", None):
                    used_model = response.model

                if not response.choices:
                    return AgentResponse(
                        answer=(
                            "⚠️ O modelo retornou uma resposta vazia. "
                            "Tente enviar a pergunta novamente ou testar outro modelo em `OPENROUTER_MODEL`."
                        ),
                        tool_calls=tool_records,
                        model=used_model,
                        error="empty_response",
                    )

                assistant_msg = response.choices[0].message
                tool_calls = getattr(assistant_msg, "tool_calls", None) or []

                if not tool_calls:
                    final_text = (assistant_msg.content or "").strip()
                    if not final_text:
                        final_text = (
                            "Não consegui gerar uma explicação textual para o resultado. "
                            "Verifique os dados calculados pelo Python nos detalhes abaixo."
                        )
                    return AgentResponse(
                        answer=final_text,
                        tool_calls=tool_records,
                        model=used_model,
                    )

                # Registra a mensagem do assistente contendo as chamadas de ferramentas
                messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments or "{}",
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                # Executa cada ferramenta solicitada em Python e devolve ao modelo
                for tc in tool_calls:
                    fn_name = tc.function.name
                    raw_args = tc.function.arguments or "{}"

                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except json.JSONDecodeError:
                        parsed_args = {}

                    try:
                        tool_result = execute_tool(fn_name, raw_args, df)
                    except (ValueError, TypeError) as tool_exc:
                        tool_result = {"erro": str(tool_exc)}

                    tool_records.append(
                        ToolExecutionRecord(
                            name=fn_name,
                            arguments=parsed_args,
                            result=tool_result,
                        )
                    )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(tool_result, ensure_ascii=False),
                        }
                    )

            return AgentResponse(
                answer=(
                    "⚠️ O assistente atingiu o limite de chamadas de ferramentas nesta pergunta. "
                    "Tente reformular a pergunta de forma mais objetiva."
                ),
                tool_calls=tool_records,
                model=used_model,
                error="max_tool_rounds_exceeded",
            )

        except Exception as exc:
            return self._format_api_error(exc)


def ask_data_pilot(
    user_message: str,
    df: pd.DataFrame,
    history: Optional[list[dict[str, str]]] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> AgentResponse:
    """Função auxiliar de alto nível para consultar o agente Data Pilot."""
    agent = DataPilotAgent(api_key=api_key, model=model)
    return agent.ask(user_message=user_message, df=df, history=history)
