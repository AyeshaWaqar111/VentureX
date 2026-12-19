"""Define the data each agent receives or returns. Pydantic checks these rules at runtime."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Reuse the same limits across forms and agent responses. Field(ge=0) means zero or more.
Text = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=900),
]
Sector = Literal["Retail", "Wholesale", "Restaurants & food"]
Money = Annotated[float, Field(ge=0, le=1_000_000_000_000, allow_inf_nan=False)]
Score = Annotated[int, Field(ge=0, le=100)]
CustomerCount = Annotated[int, Field(ge=0, le=100_000_000)]


# The form uses None for an unknown amount. Zero is a real input to the calculator.
class Brief(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    title: Annotated[str, Field(min_length=2, max_length=90)]
    idea: Annotated[str, Field(min_length=20, max_length=4000)]
    features: Annotated[str, Field(min_length=3, max_length=1000)]
    customers: Text
    sector: Sector
    assumptions: Annotated[str, Field(max_length=1200)] = ""
    price: Money | None = None
    accounts: CustomerCount | None = None
    fixed: Money | None = None
    variable: Money | None = None
    investment: Money | None = None


# The idea agent decides whether the project fits the supported customers and location.
class Profile(BaseModel):
    in_scope: bool
    scope_reason: Text
    summary: Text
    category: Text
    buyer: Text
    features: list[Text]
    value_proposition: Text
    revenue_model: Text
    assumptions: list[Text]
    missing: list[Text]


# Every market claim needs a source ID and a quote that the guardrails can check.
class Finding(BaseModel):
    kind: Literal["Customer need", "Demand indicator", "Competitor", "Opportunity", "Threat"]
    finding: Text
    competitor_name: Text | None = Field(
        default=None,
        description="Product name copied from the title or quote, for competitors only",
    )
    source_id: Text
    excerpt: Annotated[str, Field(min_length=8, max_length=300)]


# The market agent sends findings and any gaps in the evidence together.
class Market(BaseModel):
    findings: list[Finding] = Field(max_length=10)
    limitations: list[Text]


# The historical agent refers to a case by ID. The library supplies its original facts.
class Comparison(BaseModel):
    case_id: Text
    similarity: Text
    difference: Text
    lesson: Text


# Only relevant comparisons are needed, even when retrieval returns five cases.
class History(BaseModel):
    comparisons: list[Comparison] = Field(max_length=5)
    limitations: list[Text]


# The model explains assumptions and risks. finance.py calculates the actual amounts.
class FinanceNotes(BaseModel):
    assumptions_to_validate: list[Text]
    risks: list[Text]


# The risk agent proposes two evidence-based scores. Python adds the financial score
# and calculates the weighted total. Missing evidence leaves a score as None.
class Verdict(BaseModel):
    summary: Text
    risk_level: Literal["Low", "Moderate", "High", "Uncertain"]
    risk_reason: Text
    market_score: Score | None
    market_rationale: Text
    differentiation_score: Score | None
    differentiation_rationale: Text
    strengths: list[Text]
    weaknesses: list[Text]
    important_risks: list[Text]
    next_steps: list[Text] = Field(min_length=1, max_length=6)
    limitations: list[Text]
