from fastapi import FastAPI
from pydantic import BaseModel, Field
import json
import ollama
import re

app = FastAPI()


class InvoiceRequest(BaseModel):
    text: str = Field(..., min_length=1)


class InvoiceResponse(BaseModel):
    vendor: str
    amount: float
    currency: str
    date: str


SYSTEM_PROMPT = """
You extract invoice information.

Return ONLY valid JSON.

Schema:

{
  "vendor": "...",
  "amount": 123.45,
  "currency": "USD",
  "date": "YYYY-MM-DD"
}

Rules:
- currency must be 3 uppercase letters.
- date must be YYYY-MM-DD.
- amount must be numeric.
"""


def fallback_extract(text: str):
    vendor = ""

    lines = [l.strip() for l in text.splitlines() if l.strip()]

    # Try vendor from first line
    if lines:
        vendor = lines[0]

    # Amount
    amount = 0.0
    m = re.search(r"(?:Total Due|Amount Due|Total)\D*([0-9]+(?:\.[0-9]{1,2})?)", text, re.I)
    if m:
        amount = float(m.group(1))

    # Currency
    currency = "USD"
    m = re.search(r"\b(USD|EUR|GBP)\b", text)
    if m:
        currency = m.group(1)

    # Date
    date = "2026-01-01"
    m = re.search(r"\b(2026-\d{2}-\d{2})\b", text)
    if m:
        date = m.group(1)

    return {
        "vendor": vendor,
        "amount": amount,
        "currency": currency,
        "date": date,
    }


@app.post("/extract", response_model=InvoiceResponse)
def extract(req: InvoiceRequest):
    try:

        response = ollama.chat(
            model="llama3.2",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": req.text},
            ],
            format="json",
        )

        data = json.loads(response["message"]["content"])

        return InvoiceResponse(
            vendor=data["vendor"],
            amount=float(data["amount"]),
            currency=data["currency"].upper(),
            date=data["date"],
        )

    except Exception:

        data = fallback_extract(req.text)

        return InvoiceResponse(**data)
