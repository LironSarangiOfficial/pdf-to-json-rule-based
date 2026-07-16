"""Module 3: Field extraction, normalization, confidence scoring.

Regex/rule-based. Each field def -> pattern + normalizer + target section.
Swap in LLM extraction later (Level 3 bonus) w/o touching pipeline.py.
"""
from __future__ import annotations
import re
from typing import Callable, List, Optional
from models import DocumentPage

# ---------- normalizers ----------

def norm_currency(raw: str) -> float:
    cleaned = re.sub(r"[^\d.\-]", "", raw)
    try:
        return float(cleaned) if cleaned not in ("", "-", ".") else 0.0
    except ValueError:
        return 0.0


def norm_int(raw: str) -> int:
    cleaned = re.sub(r"[^\d\-]", "", raw)
    try:
        return int(cleaned) if cleaned else 0
    except ValueError:
        return 0


def norm_bool(raw: str) -> bool:
    return raw.strip().lower() in ("yes", "y", "true", "x", "checked")


def norm_str(raw: str) -> str:
    return raw.strip()


def norm_date(raw: str) -> str:
    return raw.strip()  # keep as-is str per schema; format-check lives in pydantic layer if needed


# ---------- field def ----------

class FieldSpec:
    def __init__(self, name: str, section: str, pattern: str,
                 normalizer: Callable[[str], object] = norm_str,
                 group: int = 1, base_confidence: float = 0.85):
        self.name = name
        self.section = section
        self.regex = re.compile(pattern, re.IGNORECASE)
        self.normalizer = normalizer
        self.group = group
        self.base_confidence = base_confidence


# label: value -- generic "Label: rest of line" pattern builder
def _label_pattern(label: str) -> str:
    return rf"(?:{label})\s*[:\-]\s*(.+)"


FIELD_SPECS: List[FieldSpec] = [
    # borrower_information
    FieldSpec("borrower_name", "borrower_information", _label_pattern(r"Borrower(?:'s)? Name")),
    FieldSpec("social_security_number", "borrower_information", _label_pattern(r"Social Security Number|SSN")),
    FieldSpec("date_of_birth", "borrower_information", _label_pattern(r"Date of Birth|DOB"), norm_date),
    FieldSpec("citizenship_status", "borrower_information", _label_pattern(r"Citizenship")),
    FieldSpec("alternate_names", "borrower_information", _label_pattern(r"Alternate Names?")),
    FieldSpec("credit_type", "borrower_information", _label_pattern(r"Credit Type")),
    FieldSpec("total_borrowers", "borrower_information", _label_pattern(r"Total Borrowers"), norm_int),
    FieldSpec("marital_status", "borrower_information", _label_pattern(r"Marital Status")),
    FieldSpec("number_of_dependents", "borrower_information", _label_pattern(r"(?:Number of )?Dependents"), norm_int),

    # contact_information
    FieldSpec("home_phone", "contact_information", _label_pattern(r"Home Phone")),
    FieldSpec("cell_phone", "contact_information", _label_pattern(r"Cell Phone")),
    FieldSpec("work_phone", "contact_information", _label_pattern(r"Work Phone")),
    FieldSpec("email", "contact_information", _label_pattern(r"E-?mail")),

    # address_information
    FieldSpec("street", "address_information", _label_pattern(r"Street(?: Address)?")),
    FieldSpec("city", "address_information", _label_pattern(r"City")),
    FieldSpec("state", "address_information", _label_pattern(r"State")),
    FieldSpec("zip", "address_information", _label_pattern(r"Zip(?: Code)?")),
    FieldSpec("country", "address_information", _label_pattern(r"Country")),
    FieldSpec("years_at_address", "address_information", _label_pattern(r"Years at Address"), norm_int),
    FieldSpec("months_at_address", "address_information", _label_pattern(r"Months at Address"), norm_int),
    FieldSpec("housing_type", "address_information", _label_pattern(r"Housing Type")),

    # employment_information
    FieldSpec("employer_name", "employment_information", _label_pattern(r"Employer(?:'s)? Name")),
    FieldSpec("employer_street", "employment_information", _label_pattern(r"Employer Street")),
    FieldSpec("employer_city", "employment_information", _label_pattern(r"Employer City")),
    FieldSpec("employer_state", "employment_information", _label_pattern(r"Employer State")),
    FieldSpec("employer_zip", "employment_information", _label_pattern(r"Employer Zip")),
    FieldSpec("position_title", "employment_information", _label_pattern(r"Position(?: Title)?")),
    FieldSpec("employment_start_date", "employment_information", _label_pattern(r"Employment Start Date|Start Date"), norm_date),
    FieldSpec("years_in_profession", "employment_information", _label_pattern(r"Years in (?:this )?Profession"), norm_int),
    FieldSpec("months_in_profession", "employment_information", _label_pattern(r"Months in (?:this )?Profession"), norm_int),

    # income_information
    FieldSpec("base_income", "income_information", _label_pattern(r"Base(?: Income)?"), norm_currency),
    FieldSpec("overtime_income", "income_information", _label_pattern(r"Overtime"), norm_currency),
    FieldSpec("bonus_income", "income_information", _label_pattern(r"Bonus"), norm_currency),
    FieldSpec("commission_income", "income_information", _label_pattern(r"Commission"), norm_currency),
    FieldSpec("military_income", "income_information", _label_pattern(r"Military(?: Income)?"), norm_currency),
    FieldSpec("other_income", "income_information", _label_pattern(r"Other Income"), norm_currency),
    FieldSpec("total_monthly_income", "income_information", _label_pattern(r"Total Monthly Income"), norm_currency),

    # liability_summary
    FieldSpec("total_unpaid_balance", "liability_summary", _label_pattern(r"Total Unpaid Balance"), norm_currency),
    FieldSpec("total_monthly_debt_payment", "liability_summary", _label_pattern(r"Total Monthly Debt Payment"), norm_currency),

    # real_estate_information
    FieldSpec("owns_real_estate", "real_estate_information", _label_pattern(r"Owns Real Estate"), norm_bool),
    FieldSpec("property_count", "real_estate_information", _label_pattern(r"Property Count"), norm_int),

    # loan_information
    FieldSpec("loan_amount", "loan_information", _label_pattern(r"Loan Amount"), norm_currency),
    FieldSpec("loan_purpose", "loan_information", _label_pattern(r"Loan Purpose")),
    FieldSpec("property_street", "loan_information", _label_pattern(r"Property Street")),
    FieldSpec("property_city", "loan_information", _label_pattern(r"Property City")),
    FieldSpec("property_state", "loan_information", _label_pattern(r"Property State")),
    FieldSpec("property_zip", "loan_information", _label_pattern(r"Property Zip")),
    FieldSpec("property_county", "loan_information", _label_pattern(r"Property County|County")),
    FieldSpec("occupancy_type", "loan_information", _label_pattern(r"Occupancy(?: Type)?")),
    FieldSpec("number_of_units", "loan_information", _label_pattern(r"Number of Units|Units"), norm_int),
    FieldSpec("property_value", "loan_information", _label_pattern(r"Property Value"), norm_currency),

    # property_details
    FieldSpec("mixed_use_property", "property_details", _label_pattern(r"Mixed Use Property"), norm_bool),
    FieldSpec("manufactured_home", "property_details", _label_pattern(r"Manufactured Home"), norm_bool),

    # gift_information
    FieldSpec("gift_type", "gift_information", _label_pattern(r"Gift Type")),
    FieldSpec("deposited", "gift_information", _label_pattern(r"Deposited"), norm_bool),
    FieldSpec("source", "gift_information", _label_pattern(r"Source")),
    FieldSpec("cash_or_market_value", "gift_information", _label_pattern(r"Cash or Market Value"), norm_currency),
]

REQUIRED_FIELDS = {
    "borrower_information.borrower_name",
    "borrower_information.social_security_number",
    "loan_information.loan_amount",
}


def extract_fields(pages: List[DocumentPage]) -> tuple[dict, dict, list, list]:
    """Run FIELD_SPECS against page text.

    Returns:
        section_data: {section: {field: normalized_value}}
        field_confidence: {"section.field": {"value":..,"confidence":..,"page":..,"source_text":..}}
        missing_fields: [field names not found]
        extraction_metadata: [{"page":n,"field_name":..,"source_text":..}]
    """
    section_data: dict = {}
    field_confidence: dict = {}
    extraction_metadata: list = []
    found_keys = set()

    for page in pages:
        text = page.raw_text
        for spec in FIELD_SPECS:
            key = f"{spec.section}.{spec.name}"
            if key in found_keys:
                continue  # first match wins
            m = spec.regex.search(text)
            if not m:
                continue
            raw_val = m.group(spec.group).strip()
            raw_val = raw_val.splitlines()[0].strip() if raw_val else raw_val
            value = spec.normalizer(raw_val)

            confidence = spec.base_confidence
            if page.is_scanned:
                confidence -= 0.10  # OCR is noisier than native text
            confidence = max(0.0, min(1.0, confidence))

            section_data.setdefault(spec.section, {})[spec.name] = value
            field_confidence[key] = {
                "value": value,
                "confidence": round(confidence, 2),
                "page": page.page_number,
                "source_text": raw_val,
            }
            extraction_metadata.append({
                "page": page.page_number,
                "field_name": key,
                "source_text": raw_val,
            })
            found_keys.add(key)

    missing_fields = [f for f in REQUIRED_FIELDS if f not in found_keys]
    return section_data, field_confidence, missing_fields, extraction_metadata
