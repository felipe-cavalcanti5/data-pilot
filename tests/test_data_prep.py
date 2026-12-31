"""Testes da camada de preparação e limpeza de dados (`src/data_prep.py`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_prep import CLEAN_DATA_PATH, clean_sales_data, load_clean_data, prepare_data


def _make_dirty_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Registro válido com espaços extras e status maiúsculo
            {
                "pedido_id": " PED-0001 ",
                "data": "2025-01-15",
                "produto": " Notebook Pulse 14 ",
                "categoria": " Eletrônicos ",
                "cliente_id": " CLI-001 ",
                "cidade": " São   Paulo ",
                "canal": " loja física ",
                "quantidade": 2,
                "preco_unitario": 1500.50,
                "status": " CONCLUIDO ",
            },
            # Duplicata lógica após padronização de espaços e caixa
            {
                "pedido_id": "PED-0001",
                "data": "2025-01-15",
                "produto": "Notebook Pulse 14",
                "categoria": "Eletrônicos",
                "cliente_id": "CLI-001",
                "cidade": "São Paulo",
                "canal": "loja física",
                "quantidade": 2,
                "preco_unitario": 1500.50,
                "status": "Concluído",
            },
            # Registro com data inválida (deve ser removido)
            {
                "pedido_id": "PED-0002",
                "data": "data-invalida",
                "produto": "Mouse Precision",
                "categoria": "Acessórios",
                "cliente_id": "CLI-002",
                "cidade": "Recife",
                "canal": "site",
                "quantidade": 1,
                "preco_unitario": 199.90,
                "status": "concluido",
            },
            # Registro cancelado válido
            {
                "pedido_id": "PED-0003",
                "data": "2025-02-20",
                "produto": "Garrafa Térmica",
                "categoria": "Utilidades",
                "cliente_id": "CLI-003",
                "cidade": "Manaus",
                "canal": "  aplicativo  ",
                "quantidade": 3,
                "preco_unitario": 120.25,
                "status": "Cancelado",
            },
        ]
    )


def test_clean_sales_data_removes_invalid_dates_duplicates_and_normalizes_text() -> None:
    dirty_df = _make_dirty_dataframe()
    clean_df = clean_sales_data(dirty_df)

    # 4 linhas -> 1 data inválida removida + 1 duplicata pós-padronização removida = 2 linhas
    assert len(clean_df) == 2
    assert list(clean_df["pedido_id"]) == ["PED-0001", "PED-0003"]
    assert list(clean_df["status"]) == ["concluido", "cancelado"]
    assert list(clean_df["canal"]) == ["loja física", "aplicativo"]
    assert clean_df.loc[0, "cidade"] == "São Paulo"
    assert clean_df.loc[0, "categoria"] == "Eletrônicos"
    assert pd.api.types.is_datetime64_any_dtype(clean_df["data"])
    assert clean_df.loc[0, "receita"] == pytest.approx(3001.00)
    assert clean_df.loc[1, "receita"] == pytest.approx(360.75)


def test_prepare_and_load_clean_data_uses_semicolon_and_decimal_comma(tmp_path: Path) -> None:
    raw_file = tmp_path / "sales_raw.csv"
    clean_file = tmp_path / "sales_clean.csv"

    _make_dirty_dataframe().to_csv(raw_file, index=False, encoding="utf-8")

    prepared_df = prepare_data(raw_path=raw_file, clean_path=clean_file)
    assert clean_file.exists()

    # Verifica formato físico do CSV salvo: separador ';' e decimal ','
    raw_text = clean_file.read_text(encoding="utf-8")
    header_line = raw_text.splitlines()[0]
    assert ";" in header_line
    assert "receita" in header_line.split(";")
    assert "1500,5" in raw_text or "1500,50" in raw_text
    assert "360,75" in raw_text

    # Verifica leitura fiel via load_clean_data()
    loaded_df = load_clean_data(clean_path=clean_file)
    assert len(loaded_df) == len(prepared_df) == 2
    assert pd.api.types.is_datetime64_any_dtype(loaded_df["data"])
    assert loaded_df.loc[0, "preco_unitario"] == pytest.approx(1500.50)
    assert loaded_df.loc[1, "receita"] == pytest.approx(360.75)


def test_real_sales_clean_csv_is_valid() -> None:
    assert CLEAN_DATA_PATH.exists(), "Execute src/data_prep.py para gerar data/sales_clean.csv."
    raw_text = CLEAN_DATA_PATH.read_text(encoding="utf-8")
    first_line = raw_text.splitlines()[0]
    assert ";" in first_line

    df = load_clean_data()
    assert not df.empty
    assert set(df["status"].unique()).issubset({"concluido", "cancelado"})
    assert df["data"].isna().sum() == 0
    expected_revenue = (df["quantidade"] * df["preco_unitario"]).round(2)
    pd.testing.assert_series_equal(df["receita"], expected_revenue, check_names=False)
