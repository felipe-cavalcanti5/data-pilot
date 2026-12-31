"""Camada de preparação, limpeza e carregamento dos dados de vendas do Data Pilot."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Union

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "sales.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "sales_clean.csv"

REQUIRED_COLUMNS = (
    "pedido_id",
    "data",
    "produto",
    "categoria",
    "cliente_id",
    "cidade",
    "canal",
    "quantidade",
    "preco_unitario",
    "status",
)

TEXT_COLUMNS = (
    "pedido_id",
    "produto",
    "categoria",
    "cliente_id",
    "cidade",
    "canal",
    "status",
)


def _strip_accents_and_lower(value: object) -> object:
    """Remove acentos, espaços extras e converte texto para minúsculas."""
    if pd.isna(value):
        return value
    text = " ".join(str(value).strip().split())
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return ascii_text.lower()


def _clean_text_series(series: pd.Series) -> pd.Series:
    """Remove espaços nas extremidades e colapsa espaços internos duplicados."""
    return series.map(
        lambda v: " ".join(str(v).strip().split()) if pd.notna(v) else v
    )


def clean_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa, padroniza e enriquece o DataFrame bruto de vendas.

    Etapas aplicadas:
    1. Validação das colunas esperadas.
    2. Padronização de textos (remoção de espaços extras).
    3. Normalização da coluna `status` para minúsculas sem acento.
    4. Conversão de `data` para datetime com `errors="coerce"` e remoção de datas inválidas.
    5. Conversão segura de `quantidade` e `preco_unitario` para numérico.
    6. Remoção de registros duplicados (`drop_duplicates`).
    7. Criação da coluna `receita = quantidade * preco_unitario`.
    """
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in cleaned.columns]
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes no dataset: {missing}")

    # Padroniza colunas de texto (remove espaços extras)
    for col in TEXT_COLUMNS:
        cleaned[col] = _clean_text_series(cleaned[col])

    # Normaliza status para minúsculas sem acento (ex.: concluido, cancelado)
    cleaned["status"] = cleaned["status"].map(_strip_accents_and_lower)

    # Converte data e remove registros com data inválida
    cleaned["data"] = pd.to_datetime(cleaned["data"], errors="coerce")
    cleaned = cleaned.dropna(subset=["data"])

    # Garante colunas numéricas válidas
    cleaned["quantidade"] = pd.to_numeric(cleaned["quantidade"], errors="coerce")
    cleaned["preco_unitario"] = pd.to_numeric(cleaned["preco_unitario"], errors="coerce")
    cleaned = cleaned.dropna(subset=["quantidade", "preco_unitario"])
    cleaned["quantidade"] = cleaned["quantidade"].astype(int)
    cleaned["preco_unitario"] = cleaned["preco_unitario"].astype(float)

    # Remove linhas duplicadas após padronização
    cleaned = cleaned.drop_duplicates()

    # Calcula receita por pedido
    cleaned["receita"] = (cleaned["quantidade"] * cleaned["preco_unitario"]).round(2)

    cleaned = cleaned.sort_values(["data", "pedido_id"]).reset_index(drop=True)
    return cleaned


def prepare_data(
    raw_path: Union[Path, str] = RAW_DATA_PATH,
    clean_path: Union[Path, str] = CLEAN_DATA_PATH,
) -> pd.DataFrame:
    """Lê o CSV bruto, aplica limpeza e salva `sales_clean.csv` com `;` e `,` decimal."""
    raw_file = Path(raw_path)
    clean_file = Path(clean_path)

    if not raw_file.exists():
        raise FileNotFoundError(
            f"Arquivo bruto não encontrado em: {raw_file}. "
            "Verifique se data/sales.csv está presente."
        )

    raw_df = pd.read_csv(raw_file, encoding="utf-8")
    clean_df = clean_sales_data(raw_df)

    clean_file.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(
        clean_file,
        index=False,
        sep=";",
        decimal=",",
        encoding="utf-8",
        date_format="%Y-%m-%d",
    )
    return clean_df


def load_clean_data(clean_path: Union[Path, str] = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Carrega o arquivo limpo usando obrigatoriamente `sep=';'` e `decimal=','`."""
    clean_file = Path(clean_path)

    if not clean_file.exists():
        if clean_file.resolve() == CLEAN_DATA_PATH.resolve() and RAW_DATA_PATH.exists():
            prepare_data(RAW_DATA_PATH, clean_file)
        else:
            raise FileNotFoundError(f"Arquivo limpo não encontrado em: {clean_file}")

    df = pd.read_csv(
        clean_file,
        sep=";",
        decimal=",",
        encoding="utf-8",
        parse_dates=["data"],
    )
    df["quantidade"] = df["quantidade"].astype(int)
    df["preco_unitario"] = df["preco_unitario"].astype(float)
    df["receita"] = df["receita"].astype(float)
    return df


if __name__ == "__main__":
    raw_count = len(pd.read_csv(RAW_DATA_PATH, encoding="utf-8"))
    df_clean = prepare_data()
    print(f"Registros brutos lidos: {raw_count}")
    print(f"Registros limpos salvos: {len(df_clean)}")
    print(f"Registros removidos: {raw_count - len(df_clean)}")
    print(f"Status normalizados: {df_clean['status'].value_counts().to_dict()}")
    print(f"Arquivo salvo em: {CLEAN_DATA_PATH}")
