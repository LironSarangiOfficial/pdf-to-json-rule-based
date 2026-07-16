from __future__ import annotations
import json
import sys

from pipeline import run_pipeline

PDF_PATH = "./docs/PDF.pdf"
OUTPUT_PATH = "./output/output.json"
MAX_PAGES = 3


def main():
    result = run_pipeline(PDF_PATH, max_pages=MAX_PAGES)

    out = {
        "borrower_information": result.data.borrower_information.model_dump(),
        "contact_information": result.data.contact_information.model_dump(),
        "address_information": result.data.address_information.model_dump(),
        "employment_information": result.data.employment_information.model_dump(),
        "income_information": result.data.income_information.model_dump(),
        "assets": [a.model_dump() for a in result.data.assets],
        "other_assets": result.data.other_assets.model_dump(),
        "total_assets": result.data.total_assets,
        "liabilities": [l.model_dump() for l in result.data.liabilities],
        "liability_summary": result.data.liability_summary.model_dump(),
        "real_estate_information": result.data.real_estate_information.model_dump(),
        "loan_information": result.data.loan_information.model_dump(),
        "property_details": result.data.property_details.model_dump(),
        "gift_information": result.data.gift_information.model_dump(),
        "_meta": {
            "field_confidence": result.field_confidence,
            "missing_fields": result.missing_fields,
            "extraction_trace": result.extraction_metadata,
        },
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    print(
        f"Wrote {OUTPUT_PATH}. Missing required fields: {result.missing_fields}", file=sys.stderr)


if __name__ == "__main__":
    main()
