"""Request / response models for the API (pydantic v2).

Clients can use readable snake_case names or the original dataset column names; both are accepted.
Past-due counts allow up to 98 because the source data uses 96/98 as placeholder codes, which
the cleaning step handles the same way at scoring time as at training time.
"""

from __future__ import annotations

from typing import Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from ..data import RAW_FEATURES

FIELD_TO_RAW = {
    "revolving_utilization": "RevolvingUtilizationOfUnsecuredLines",
    "age": "age",
    "past_due_30_59": "NumberOfTime30-59DaysPastDueNotWorse",
    "debt_ratio": "DebtRatio",
    "monthly_income": "MonthlyIncome",
    "open_credit_lines": "NumberOfOpenCreditLinesAndLoans",
    "times_90_late": "NumberOfTimes90DaysLate",
    "real_estate_loans": "NumberRealEstateLoansOrLines",
    "past_due_60_89": "NumberOfTime60-89DaysPastDueNotWorse",
    "dependents": "NumberOfDependents",
}
assert set(FIELD_TO_RAW.values()) == set(RAW_FEATURES)


def _alias(name):
    return AliasChoices(name, FIELD_TO_RAW[name])


class Borrower(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        json_schema_extra={"example": {
            "revolving_utilization": 0.3, "age": 45, "past_due_30_59": 0, "debt_ratio": 0.35,
            "monthly_income": 5400, "open_credit_lines": 8, "times_90_late": 0,
            "real_estate_loans": 1, "past_due_60_89": 0, "dependents": 1,
        }},
    )
    revolving_utilization: float = Field(ge=0, description="Balance / credit limit (1.0 = at limit)",
                                         validation_alias=_alias("revolving_utilization"))
    age: int = Field(ge=18, le=100, validation_alias=_alias("age"))
    past_due_30_59: int = Field(ge=0, le=98, validation_alias=_alias("past_due_30_59"))
    debt_ratio: float = Field(ge=0, validation_alias=_alias("debt_ratio"))
    monthly_income: Optional[float] = Field(default=None, ge=0, description="Omit / null if unknown",
                                            validation_alias=_alias("monthly_income"))
    open_credit_lines: int = Field(ge=0, le=1000, validation_alias=_alias("open_credit_lines"))
    times_90_late: int = Field(ge=0, le=98, validation_alias=_alias("times_90_late"))
    real_estate_loans: int = Field(ge=0, le=1000, validation_alias=_alias("real_estate_loans"))
    past_due_60_89: int = Field(ge=0, le=98, validation_alias=_alias("past_due_60_89"))
    dependents: Optional[float] = Field(default=None, ge=0, le=100, description="Omit / null if unknown",
                                        validation_alias=_alias("dependents"))
    reference_id: Optional[str] = Field(default=None, max_length=64,
                                        description="Your own id for this borrower; lets delayed outcome labels "
                                                    "be joined to the logged prediction for performance monitoring")

    def to_raw(self) -> dict:
        """Dict keyed by the original dataset column names (what the pipeline expects)."""
        return {FIELD_TO_RAW[k]: v for k, v in self.model_dump(exclude={"reference_id"}).items()}


class Prediction(BaseModel):
    default_probability: float
    risk_band: str
    flagged_high_risk: bool


class PredictResponse(Prediction):
    request_id: str
    model_version: str
    threshold: float


class BatchRequest(BaseModel):
    borrowers: list[Borrower] = Field(min_length=1)


class BatchResponse(BaseModel):
    request_id: str
    model_version: str
    threshold: float
    predictions: list[Prediction]
