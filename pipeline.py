"""Orchestrator. Wires ingestion -> field extraction -> table extraction ->
pydantic validation -> ExtractionResult.
"""
from __future__ import annotations
from typing import List
import pdfplumber

from models import (
    LoanApplication, ExtractionResult, Asset, Liability,
)
from ocr_engine import ingest_pdf
from field_extractor import extract_fields, norm_currency


def _extract_table_rows(pdf_path: str, page_index: int, header_hint: str) -> List[List[str]]:
    """Grab table rows on given page whose header row contains header_hint.
    Best-effort: returns [] if no matching table found.
    """
    with pdfplumber.open(pdf_path) as pdf:
        if page_index >= len(pdf.pages):
            return []
        tables = pdf.pages[page_index].extract_tables()
        for table in tables:
            if not table or not table[0]:
                continue
            header_row = " ".join(c or "" for c in table[0]).lower()
            if header_hint.lower() in header_row:
                return table[1:]  # drop header
    return []


def _rows_to_assets(rows: List[List[str]]) -> List[Asset]:
    assets = []
    for row in rows:
        cells = [c or "" for c in row]
        if len(cells) < 4:
            continue
        assets.append(Asset(
            account_type=cells[0].strip(),
            financial_institution=cells[1].strip(),
            account_number=cells[2].strip(),
            market_value=norm_currency(cells[3]),
        ))
    return assets


def _rows_to_liabilities(rows: List[List[str]]) -> List[Liability]:
    liabilities = []
    for row in rows:
        cells = [c or "" for c in row]
        if len(cells) < 5:
            continue
        liabilities.append(Liability(
            account_type=cells[0].strip(),
            company_name=cells[1].strip(),
            account_number=cells[2].strip(),
            unpaid_balance=norm_currency(cells[3]),
            monthly_payment=norm_currency(cells[4]),
            paid_before_closing=(cells[5].strip().lower() in ("yes", "y", "true")) if len(cells) > 5 else False,
        ))
    return liabilities


def run_pipeline(pdf_path: str, max_pages: int = 3) -> ExtractionResult:
    pages = ingest_pdf(pdf_path, max_pages=max_pages)
    section_data, field_confidence, missing_fields, extraction_metadata = extract_fields(pages)

    # tables: assets/liabilities live on page 2 (index 1) per spec
    asset_rows = _extract_table_rows(pdf_path, 1, "account")
    liability_rows = _extract_table_rows(pdf_path, 1, "unpaid")
    assets = _rows_to_assets(asset_rows)
    liabilities = _rows_to_liabilities(liability_rows)

    app = LoanApplication(**section_data)
    app.assets = assets
    app.liabilities = liabilities
    app.total_assets = round(sum(a.market_value for a in assets), 2)

    if not app.liability_summary.total_unpaid_balance:
        app.liability_summary.total_unpaid_balance = round(sum(l.unpaid_balance for l in liabilities), 2)
    if not app.liability_summary.total_monthly_debt_payment:
        app.liability_summary.total_monthly_debt_payment = round(sum(l.monthly_payment for l in liabilities), 2)

    return ExtractionResult(
        data=app,
        field_confidence=field_confidence,
        missing_fields=missing_fields,
        extraction_metadata=extraction_metadata,
    )
