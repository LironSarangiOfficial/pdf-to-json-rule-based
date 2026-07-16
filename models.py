"""Pydantic schemas. All output structs live here."""
from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class FieldValue(BaseModel):
    """Wraps extracted val w/ confidence + provenance."""
    value: object = None
    confidence: float = 0.0
    page: Optional[int] = None
    source_text: Optional[str] = None


class BorrowerInformation(BaseModel):
    borrower_name: str = ""
    social_security_number: str = ""
    date_of_birth: str = ""
    citizenship_status: str = ""
    alternate_names: str = ""
    credit_type: str = ""
    total_borrowers: int = 0
    marital_status: str = ""
    number_of_dependents: int = 0


class ContactInformation(BaseModel):
    home_phone: str = ""
    cell_phone: str = ""
    work_phone: str = ""
    email: str = ""


class AddressInformation(BaseModel):
    street: str = ""
    city: str = ""
    state: str = ""
    zip: str = ""
    country: str = ""
    years_at_address: int = 0
    months_at_address: int = 0
    housing_type: str = ""


class EmploymentInformation(BaseModel):
    employer_name: str = ""
    employer_street: str = ""
    employer_city: str = ""
    employer_state: str = ""
    employer_zip: str = ""
    position_title: str = ""
    employment_start_date: str = ""
    years_in_profession: int = 0
    months_in_profession: int = 0


class IncomeInformation(BaseModel):
    base_income: float = 0.0
    overtime_income: float = 0.0
    bonus_income: float = 0.0
    commission_income: float = 0.0
    military_income: float = 0.0
    other_income: float = 0.0
    total_monthly_income: float = 0.0


class Asset(BaseModel):
    account_type: str = ""
    financial_institution: str = ""
    account_number: str = ""
    market_value: float = 0.0


class OtherAssets(BaseModel):
    other_assets_present: bool = False
    other_assets: List[str] = Field(default_factory=list)


class Liability(BaseModel):
    account_type: str = ""
    company_name: str = ""
    account_number: str = ""
    unpaid_balance: float = 0.0
    monthly_payment: float = 0.0
    paid_before_closing: bool = False


class LiabilitySummary(BaseModel):
    total_unpaid_balance: float = 0.0
    total_monthly_debt_payment: float = 0.0


class RealEstateInformation(BaseModel):
    owns_real_estate: bool = False
    property_count: int = 0


class LoanInformation(BaseModel):
    loan_amount: float = 0.0
    loan_purpose: str = ""
    property_street: str = ""
    property_city: str = ""
    property_state: str = ""
    property_zip: str = ""
    property_county: str = ""
    occupancy_type: str = ""
    number_of_units: int = 0
    property_value: float = 0.0


class PropertyDetails(BaseModel):
    mixed_use_property: bool = False
    manufactured_home: bool = False


class GiftInformation(BaseModel):
    gift_type: str = ""
    deposited: bool = False
    source: str = ""
    cash_or_market_value: float = 0.0


class DocumentPage(BaseModel):
    """One page's raw content post OCR/parse."""
    page_number: int
    raw_text: str = ""
    is_scanned: bool = False
    words: List[dict] = Field(default_factory=list)  # bbox/word data if avail


class LoanApplication(BaseModel):
    borrower_information: BorrowerInformation = Field(default_factory=BorrowerInformation)
    contact_information: ContactInformation = Field(default_factory=ContactInformation)
    address_information: AddressInformation = Field(default_factory=AddressInformation)
    employment_information: EmploymentInformation = Field(default_factory=EmploymentInformation)
    income_information: IncomeInformation = Field(default_factory=IncomeInformation)
    assets: List[Asset] = Field(default_factory=list)
    other_assets: OtherAssets = Field(default_factory=OtherAssets)
    total_assets: float = 0.0
    liabilities: List[Liability] = Field(default_factory=list)
    liability_summary: LiabilitySummary = Field(default_factory=LiabilitySummary)
    real_estate_information: RealEstateInformation = Field(default_factory=RealEstateInformation)
    loan_information: LoanInformation = Field(default_factory=LoanInformation)
    property_details: PropertyDetails = Field(default_factory=PropertyDetails)
    gift_information: GiftInformation = Field(default_factory=GiftInformation)

    @field_validator("total_assets", "liability_summary")
    @classmethod
    def _noop(cls, v):
        return v


class ExtractionResult(BaseModel):
    """Top-level output. Data + confidence/meta side channel."""
    data: LoanApplication
    field_confidence: dict = Field(default_factory=dict)   # field_name -> FieldValue
    missing_fields: List[str] = Field(default_factory=list)
    extraction_metadata: List[dict] = Field(default_factory=list)  # page-wise trace
