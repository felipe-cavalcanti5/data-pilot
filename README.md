# 🧭 Data Pilot

Painel de vendas interativo em Python com chat analítico orientado por ferramentas (*tool calling*), construído em camadas limpas e **sem frameworks de agentes** (sem LangChain, CrewAI ou LlamaIndex).

> **Regra de Ouro da Arquitetura:** **O Python calcula, a IA só explica.**
> O modelo de linguagem nunca inventa ou estima números: ele seleciona a ferramenta Python adequada via *tool calling*, recebe o resultado exato calculado em tempo real sobre o mesmo dataset do painel e redige a resposta em português com clareza.

---

## Visão Geral e Arquitetura

O projeto foi organizado com separação clara de responsabilidades:

```text
data-pilot/
├── app.py                        # Aplicação Streamlit (Painel de Vendas + Conversa com os Dados)
├── data/
│   ├── sales.csv                 # Base bruta de vendas (500 registros de 2025)
│   └── sales_clean.csv           # Base limpa gerada por src/data_prep.py (sep=";" e decimal=",")
├── src/
│   ├── __init__.py
│   ├── data_prep.py              # Limpeza, padronização, cálculo de receita e carga dos dados
│   ├── metrics.py                # Funções puras de métricas de negócio
│   ├── tools.py                  # Schemas JSON de tool calling + roteador/executor Python
│   └── agent.py                  # Integração direta com OpenRouter (SDK openai) e ciclo de tool calling
├── tests/
│   ├── __init__.py
│   ├── test_data_prep.py         # Testes de limpeza, padronização e leitura com sep=";" e decimal=","
│   ├── test_metrics.py           # Testes de precisão de todas as 9 funções de métricas
│   └── test_tools_and_agent.py   # Testes do roteador de ferramentas e do ciclo do agente (mockado)
├── assets/                       # Pasta pronta para os prints de demonstração (painel.png e chat.png)
├── .env.example                  # Modelo de variáveis de ambiente (sem chaves reais)
├── .gitignore                    # Protege .env, ambientes virtuais e arquivos temporários
├── requirements.txt              # Dependências do projeto
└── README.md
```

### Fluxo de Dados e Execução

1. **Preparação (`src/data_prep.py`):** lê `data/sales.csv`, converte datas com `errors="coerce"` descartando inválidas, remove espaços extras de textos, normaliza `status` para minúsculas sem acento (`concluido`, `cancelado`), remove duplicatas, cria `receita = quantidade * preco_unitario` e salva `data/sales_clean.csv` com separador `;` e vírgula decimal `,`.
2. **Métricas (`src/metrics.py`):** todas as métricas de vendas filtram **pedidos concluídos** (`status == "concluido"`), enquanto a taxa de cancelamento considera **todos os pedidos válidos**. Tanto o painel quanto o chat consomem exatamente as mesmas funções.
3. **Ferramentas (`src/tools.py`):** descreve cada métrica em JSON Schema e despacha a chamada retornada pelo modelo para a função Python exata.
4. **Agente (`src/agent.py`):** conecta-se diretamente ao OpenRouter (`https://openrouter.ai/api/v1`) via SDK oficial `openai`, gerencia o loop de `tool_calls` → execução Python → mensagem `role="tool"` → resposta final em português, com tratamento gracioso de erros (chave ausente, limite 429, timeout ou modelos sem suporte a *tool calling*).
5. **Interface (`app.py`):** aplicativo Streamlit com barra lateral de dois menus (**Painel de Vendas** e **Conversa com os Dados**), gráficos interativos em Plotly e auditoria transparente das ferramentas chamadas pelo chat.

---

## Origem e Formato dos Dados

- **Entrada bruta:** `data/sales.csv` com as colunas:
  `pedido_id, data, produto, categoria, cliente_id, cidade, canal, quantidade, preco_unitario, status`
- **Saída limpa:** `data/sales_clean.csv` contendo a coluna adicional `receita`, salvo e lido obrigatoriamente com:
  - Separador de colunas: `;` (`sep=";"`)
  - Separador decimal: `,` (`decimal=","`)

---

## Instalação e Execução

### 1. Clonar e criar o ambiente virtual

```bash
python -m venv .venv
```

Ative o ambiente virtual:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 3. Configurar as variáveis de ambiente (`.env`)

Copie o arquivo de exemplo `.env.example` para `.env`:

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **Linux / macOS:**
  ```bash
  cp .env.example .env
  ```

Edite o `.env` com sua chave do [OpenRouter](https://openrouter.ai/keys):

```env
OPENROUTER_API_KEY=sk-or-v1-sua-chave-real
OPENROUTER_MODEL=openrouter/free
```

> **Segurança:** o arquivo `.env` já está listado no `.gitignore` e nunca deve ser versionado. Caso um modelo gratuito roteado por `openrouter/free` não suporte *tool calling* ou atinja limite temporário (429), você pode trocar `OPENROUTER_MODEL` por outro modelo compatível (ex.: `openai/gpt-4o-mini` ou `google/gemini-2.0-flash-001`).

### 4. Preparar os dados limpos (opcional — o app também gera automaticamente se necessário)

```bash
python -m src.data_prep
```

### 5. Executar a aplicação

```bash
streamlit run app.py
```

### 6. Rodar os testes automatizados

```bash
pytest -v
```

---

## Ferramentas Disponíveis para o Modelo (*Tool Calling*)

Todas as ferramentas abaixo estão registradas em `src/tools.py` e executam funções puras de `src/metrics.py`:

| Ferramenta | Parâmetros | Pergunta de negócio que responde |
| :--- | :--- | :--- |
| `get_total_revenue` | `categoria` *(opcional)* | Qual é a receita total de vendas concluídas (geral ou por categoria)? |
| `get_total_orders` | `categoria` *(opcional)* | Quantos pedidos concluídos foram realizados (geral ou por categoria)? |
| `get_average_ticket` | `categoria` *(opcional)* | Qual é o ticket médio por pedido concluído? |
| `get_unique_customers` | `categoria` *(opcional)* | Quantos clientes únicos realizaram compras concluídas? |
| `get_cancellation_rate` | `categoria` *(opcional)* | Qual é a taxa de cancelamento (%) sobre todos os pedidos válidos? |
| `get_monthly_revenue` | `categoria` *(opcional)* | Como evoluiu a receita (e volume de pedidos) mês a mês (`YYYY-MM`)? |
| `get_revenue_per_customer` | `categoria` *(opcional)* | Qual é a receita média gerada por cliente único? |
| `get_top_cities` | `top_n` *(padrão: 5)*, `categoria` *(opcional)* | Quais são as cidades que mais vendem em receita? |
| `get_metrics_by_period` | `data_inicio` *(YYYY-MM-DD)*, `data_fim` *(YYYY-MM-DD)*, `categoria` *(opcional)* | Qual foi a receita, pedidos, ticket médio, clientes e cancelamento em um intervalo de datas? |

---

## Evoluções e Melhorias Implementadas

- **Receita Média por Cliente (`get_revenue_per_customer`):** novo indicador exibido como KPI no painel e disponível como ferramenta no chat analítico.
- **Ranking Top 5 Cidades (`get_top_cities`):** nova métrica de concentração geográfica com gráfico horizontal interativo em Plotly no painel e consulta direta no chat.
- **Consulta por Período de Datas (`get_metrics_by_period`):** ferramenta parametrizada com `data_inicio` e `data_fim` (`YYYY-MM-DD`) e filtro opcional de categoria, validando formato e ordem das datas.
- **Transparência no Chat:** cada resposta exibe um bloco expansível opcional (`st.expander`) com a ferramenta Python executada, os parâmetros enviados pelo modelo e o retorno bruto calculado, comprovando 100% de aderência aos números do painel.
- **Estrutura de Portfólio e Qualidade:** separação em camadas (`data/`, `src/`, `tests/`), validação automatizada com `pytest`, tratamento gracioso de erros da API e proteção de credenciais via `.gitignore`.

---

## Demonstração

Após executar `streamlit run app.py` localmente, salve as capturas de tela da aplicação dentro da pasta `assets/` com os nomes `painel.png` e `chat.png` para exibi-las automaticamente abaixo:

### Painel de Vendas
![Painel de Vendas do Data Pilot](assets/painel.png)

### Conversa com os Dados (Tool Calling)
![Chat Analítico do Data Pilot](assets/chat.png)
