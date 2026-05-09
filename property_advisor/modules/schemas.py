"""
Shared data schemas for the AI Property Investment Advisor.

Defines all dataclasses, enums, and hardcoded government scheme data
used across the 5 modules: Knowledge Graph, Expert System, Price Predictor,
Risk Assessor, and LLM Advisor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


# ============================================================
# Enums
# ============================================================

class State(str, Enum):
    NSW = "NSW"
    VIC = "VIC"
    WA = "WA"


class PropertyType(str, Enum):
    HOUSE = "HOUSE"
    APARTMENT = "APARTMENT"
    TOWNHOUSE = "TOWNHOUSE"
    UNKNOWN = "UNKNOWN"


class PriceSegment(str, Enum):
    LOW = "LOW"
    MID = "MID"
    HIGH = "HIGH"


class RentSegment(str, Enum):
    LOW = "LOW"
    MID = "MID"
    HIGH = "HIGH"


class SchemeType(str, Enum):
    FHBG = "FHBG"
    FHOG = "FHOG"
    HELP_TO_BUY = "HELP_TO_BUY"
    STAMP_DUTY_EXEMPTION = "STAMP_DUTY_EXEMPTION"


# ============================================================
# CSV Data Models (mirror processed CSV columns)
# ============================================================

@dataclass
class Property:
    state: str
    suburb: str
    postcode: int
    price: float
    sold_date: str
    sold_year: int
    sold_month_name: str
    property_type: str
    source_file: str
    price_log: float
    price_segment: str


@dataclass
class Rental:
    state: str
    suburb: str
    postcode: int
    rent_weekly: float
    property_type: str
    bedrooms: Optional[float]
    bathrooms: Optional[float]
    parking: Optional[float]
    latitude: Optional[float]
    longitude: Optional[float]
    source_file: str
    annual_rent: float
    rent_segment: str


@dataclass
class IncomeRecord:
    region_code: int
    region_name: str
    state: str
    year: int
    income_earners_count: Optional[float]
    median_age: Optional[float]
    total_income_million: Optional[float]
    median_income: float
    mean_income: float
    main_income_source_pct: Optional[float]
    income_log: float
    income_segment: str


# ============================================================
# Knowledge Graph Node Dataclasses
# ============================================================

@dataclass
class SuburbNode:
    suburb_id: str
    suburb: str
    state: str
    postcode: int


@dataclass
class RentalNode:
    rental_id: str
    suburb: str
    state: str
    postcode: int
    avg_weekly_rent: float
    median_weekly_rent: float
    avg_annual_rent: float
    rental_listing_count: int


@dataclass
class IncomeRegionNode:
    region_id: int
    region_name: str
    state: str


@dataclass
class PropertyTypeNode:
    property_type_id: str
    property_type: str


@dataclass
class MacroIndicator:
    indicator_id: str
    indicator_type: str   # "cash_rate" or "cpi"
    date: str
    value: float


# ============================================================
# Government Scheme Dataclasses (hardcoded for NSW/VIC/WA)
# ============================================================

@dataclass
class GovernmentScheme:
    scheme_type: SchemeType
    name: str
    description: str
    min_age: Optional[int]
    max_income_single: Optional[float]
    max_income_couple: Optional[float]
    min_deposit_pct: Optional[float]
    max_deposit_pct: Optional[float]
    max_property_price: Dict[str, float]
    new_property_only: bool
    applicable_states: List[str]
    grant_amount: Optional[Dict[str, float]] = None
    government_equity_pct: Optional[float] = None


@dataclass
class StampDutyRule:
    state: str
    fhb_exemption_threshold: float
    fhb_concession_threshold: float
    general_rate_pct: float


def get_government_schemes() -> List[GovernmentScheme]:
    """Return hardcoded government scheme data for NSW, VIC, WA."""
    return [
        GovernmentScheme(
            scheme_type=SchemeType.FHBG,
            name="First Home Buyer Guarantee",
            description=(
                "Allows eligible first home buyers to purchase with a deposit "
                "as low as 5% without paying Lenders Mortgage Insurance."
            ),
            min_age=18,
            max_income_single=125_000.0,
            max_income_couple=200_000.0,
            min_deposit_pct=5.0,
            max_deposit_pct=20.0,
            max_property_price={
                "NSW": 900_000.0,
                "VIC": 800_000.0,
                "WA": 600_000.0,
            },
            new_property_only=False,
            applicable_states=["NSW", "VIC", "WA"],
        ),
        GovernmentScheme(
            scheme_type=SchemeType.FHOG,
            name="First Home Owner Grant",
            description=(
                "One-off grant for first home buyers purchasing or building "
                "a new residential property."
            ),
            min_age=18,
            max_income_single=None,
            max_income_couple=None,
            min_deposit_pct=None,
            max_deposit_pct=None,
            max_property_price={
                "NSW": 600_000.0,
                "VIC": 750_000.0,
                "WA": 750_000.0,
            },
            new_property_only=True,
            applicable_states=["NSW", "VIC", "WA"],
            grant_amount={
                "NSW": 10_000.0,
                "VIC": 10_000.0,
                "WA": 10_000.0,
            },
        ),
        GovernmentScheme(
            scheme_type=SchemeType.HELP_TO_BUY,
            name="Help to Buy",
            description=(
                "Government takes an equity share (up to 40% new, 30% existing) "
                "to reduce the purchase price for eligible buyers."
            ),
            min_age=18,
            max_income_single=90_000.0,
            max_income_couple=120_000.0,
            min_deposit_pct=2.0,
            max_deposit_pct=None,
            max_property_price={
                "NSW": 950_000.0,
                "VIC": 850_000.0,
                "WA": 650_000.0,
            },
            new_property_only=False,
            applicable_states=["NSW", "VIC", "WA"],
            government_equity_pct=40.0,
        ),
        GovernmentScheme(
            scheme_type=SchemeType.STAMP_DUTY_EXEMPTION,
            name="Stamp Duty Exemption / Concession",
            description=(
                "First home buyers may be exempt from or receive a concession "
                "on transfer (stamp) duty depending on the property price."
            ),
            min_age=18,
            max_income_single=None,
            max_income_couple=None,
            min_deposit_pct=None,
            max_deposit_pct=None,
            max_property_price={
                "NSW": 800_000.0,
                "VIC": 600_000.0,
                "WA": 430_000.0,
            },
            new_property_only=False,
            applicable_states=["NSW", "VIC", "WA"],
        ),
    ]


def get_stamp_duty_rules() -> List[StampDutyRule]:
    """Return stamp duty thresholds for first home buyers in NSW, VIC, WA."""
    return [
        StampDutyRule(
            state="NSW",
            fhb_exemption_threshold=800_000.0,
            fhb_concession_threshold=1_000_000.0,
            general_rate_pct=4.5,
        ),
        StampDutyRule(
            state="VIC",
            fhb_exemption_threshold=600_000.0,
            fhb_concession_threshold=750_000.0,
            general_rate_pct=5.5,
        ),
        StampDutyRule(
            state="WA",
            fhb_exemption_threshold=430_000.0,
            fhb_concession_threshold=530_000.0,
            general_rate_pct=5.15,
        ),
    ]


# ============================================================
# User Input / Output Dataclasses
# ============================================================

@dataclass
class UserProfile:
    age: int
    annual_income: float
    partner_income: Optional[float]
    savings: float
    is_first_home_buyer: bool
    has_owned_property_last_10_years: bool
    preferred_states: List[str]
    preferred_property_types: List[str]
    max_budget: float
    min_bedrooms: Optional[int] = None
    is_new_property: Optional[bool] = None


@dataclass
class EligibilityResult:
    scheme: SchemeType
    eligible: bool
    reason: str
    max_property_price: Optional[float] = None
    grant_amount: Optional[float] = None
    government_equity_pct: Optional[float] = None


@dataclass
class SuburbRecommendation:
    suburb_id: str
    suburb: str
    state: str
    postcode: int
    median_price: Optional[float] = None
    avg_weekly_rent: Optional[float] = None
    rental_yield_pct: Optional[float] = None
    median_income: Optional[float] = None
    affordability_score: Optional[float] = None
    overall_score: float = 0.0
    rank: int = 0
    available_property_types: List[str] = field(default_factory=list)
    eligible_schemes: List[SchemeType] = field(default_factory=list)


@dataclass
class PricePrediction:
    suburb: str
    state: str
    property_type: str
    predicted_price: float
    confidence_lower: float
    confidence_upper: float
    model_used: str


@dataclass
class RiskAssessment:
    suburb: str
    state: str
    price_volatility: float
    rental_vacancy_risk: str
    affordability_stress: float
    overall_risk_level: str


@dataclass
class AdvisorResponse:
    user_profile: UserProfile
    eligible_schemes: List[EligibilityResult]
    recommended_suburbs: List[SuburbRecommendation]
    price_predictions: List[PricePrediction]
    risk_assessments: List[RiskAssessment]
    llm_summary: str
    timestamp: str


@dataclass
class RankingCriteria:
    states: Optional[List[str]] = None
    property_types: Optional[List[str]] = None
    max_price: Optional[float] = None
    min_rental_yield: Optional[float] = None
    weight_price: float = 0.3
    weight_rental_yield: float = 0.3
    weight_affordability: float = 0.2
    weight_sale_volume: float = 0.2
    limit: int = 20
