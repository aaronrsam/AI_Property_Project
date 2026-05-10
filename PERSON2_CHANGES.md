# Yajat Deliverables — Knowledge Graph + Backend Foundations

## What Was Built

### New Files

```
AI_Property_Project/
  property_advisor/
    __init__.py                         # Package init
    modules/
      __init__.py                       # Re-exports all schemas + KG class
      schemas.py                        # Shared dataclasses, enums, scheme data
      knowledge_graph.py                # NetworkX knowledge graph + queries
  data/raw/
    rba_cash_rate.csv                   # RBA F1.1 monthly cash rate (1969–Apr 2026)
    rba_cpi.csv                         # RBA G1 quarterly CPI index (1922–Q1 2026)
```

No existing files were modified.

---

## schemas.py — Shared Data Contracts

### Enums
| Enum | Values |
|------|--------|
| `State` | NSW, VIC, WA |
| `PropertyType` | HOUSE, APARTMENT, TOWNHOUSE, UNKNOWN |
| `PriceSegment` | LOW, MID, HIGH |
| `RentSegment` | LOW, MID, HIGH |
| `SchemeType` | FHBG, FHOG, HELP_TO_BUY, STAMP_DUTY_EXEMPTION |

### CSV Data Models (mirror processed CSVs)
| Dataclass | Mirrors |
|-----------|---------|
| `Property` | property_features.csv |
| `Rental` | rental_features.csv |
| `IncomeRecord` | income_features.csv |

### KG Node Dataclasses
`SuburbNode`, `RentalNode`, `IncomeRegionNode`, `PropertyTypeNode`, `MacroIndicator`

### Government Schemes (hardcoded for NSW/VIC/WA)
| Dataclass | Purpose |
|-----------|---------|
| `GovernmentScheme` | Scheme rules: age, income limits, deposit range, price caps per state |
| `StampDutyRule` | Exemption/concession thresholds per state |

**Factory functions:**
- `get_government_schemes()` → list of 4 schemes (FHBG, FHOG, Help to Buy, Stamp Duty)
- `get_stamp_duty_rules()` → list of 3 state rules

**Hardcoded scheme values:**

| Scheme | NSW Cap | VIC Cap | WA Cap | Key Rule |
|--------|---------|---------|--------|----------|
| FHBG | $900k | $800k | $600k | Age ≥18, no property 10yr, 5–20% deposit |
| FHOG | $600k | $750k | $750k | New property only, $10k grant |
| Help to Buy | $950k | $850k | $650k | Income ≤$90k/$120k, ≥2% deposit, govt equity 30–40% |
| Stamp Duty | $800k | $600k | $430k | Full exemption below threshold |

### User Input/Output Dataclasses
| Dataclass | Used By |
|-----------|---------|
| `UserProfile` | All modules — user's age, income, savings, preferences |
| `EligibilityResult` | Person 3 (expert system output) |
| `SuburbRecommendation` | KG queries + Person 4 UI |
| `PricePrediction` | Person 4 (ML model output) |
| `RiskAssessment` | Person 3 (Bayesian network output) |
| `AdvisorResponse` | Person 4 (aggregated final output for LLM) |
| `RankingCriteria` | KG suburb ranking weights + filters |

---

## knowledge_graph.py — PropertyKnowledgeGraph

### Graph Stats
- **7,870 nodes**: 2,160 suburbs · 2,527 income regions · 2,074 rental · 1,099 macro indicators · 4 schemes · 3 states · 3 property types
- **18,887 edges** across 7 relationship types

### Node Types
| Type | Count | Source |
|------|-------|--------|
| suburb | 2,160 | Aaron's kg_suburb_nodes.csv |
| income_region | 2,527 | Aaron's kg_income_region_nodes.csv |
| rental | 2,074 | Aaron's kg_rental_nodes.csv |
| macro_indicator | 1,099 | RBA cash rate (683) + CPI (416) |
| scheme | 4 | Hardcoded from schemas.py |
| state | 3 | NSW, VIC, WA |
| property_type | 3 | HOUSE, APARTMENT, TOWNHOUSE |

### Edge Types
| Relationship | Count | Meaning |
|-------------|-------|---------|
| ELIGIBLE_FOR | 5,920 | Suburb → Scheme (median price ≤ cap) |
| HAS_PROPERTY_TYPE | 3,474 | Suburb → PropertyType |
| AFFECTED_BY | 3,297 | State → MacroIndicator (cash rate/CPI) |
| IN_INCOME_REGION | 2,160 | Suburb → IncomeRegion |
| LOCATED_IN | 2,160 | Suburb → State |
| BELONGS_TO_STATE | 1,398 | IncomeRegion → State |
| HAS_RENTAL_MARKET | 478 | Suburb → Rental (only where data overlaps) |

### Enriched Suburb Attributes
Each suburb node has computed attributes added during graph build:
- `median_price`, `mean_price`, `price_std`, `sale_count`, `min_price`, `max_price`
- `rental_yield_pct` (for 478 suburbs with rental data overlap)

### Query Functions

| Function | Signature | Returns |
|----------|-----------|---------|
| `get_eligible_suburbs` | `(scheme: SchemeType, state?, max_price?)` | `List[SuburbRecommendation]` |
| `rank_suburbs` | `(criteria: RankingCriteria)` | `List[SuburbRecommendation]` ranked by weighted score |
| `get_suburb_details` | `(suburb_id: str)` | `dict` with all attributes + connections |
| `get_suburbs_by_state` | `(state: str)` | `List[str]` suburb IDs |
| `search_suburbs` | `(query: str)` | `List[dict]` substring match |
| `get_graph_stats` | `()` | `dict` node/edge counts by type |
| `get_macro_indicators` | `(indicator_type, start_date?, end_date?)` | `List[dict]` time-series |
| `evaluate_precision_recall` | `(scheme, state, gold_standard)` | `dict` with P/R/F1 |
| `benchmark_query` | `(func, *args, n_runs=10)` | `dict` timing stats |

### Ranking Algorithm (`rank_suburbs`)
Weighted multi-criteria scoring:
- `weight_price` (0.3): lower median price → higher score
- `weight_rental_yield` (0.3): higher yield → higher score
- `weight_affordability` (0.2): income-to-mortgage ratio
- `weight_sale_volume` (0.2): log-scaled transaction count (market liquidity)

---

## How to Use

```python
from property_advisor.modules import (
    PropertyKnowledgeGraph,
    SchemeType,
    RankingCriteria,
    UserProfile,
    EligibilityResult,
    get_government_schemes,
)

# Build graph (takes ~15 seconds due to 3.4M row property CSV)
kg = PropertyKnowledgeGraph(data_dir="data/processed")
kg.build_graph()

# Find suburbs eligible for FHBG in NSW
suburbs = kg.get_eligible_suburbs(SchemeType.FHBG, state="NSW")

# Rank suburbs with custom weights
ranked = kg.rank_suburbs(RankingCriteria(
    states=["NSW"],
    max_price=800_000,
    weight_rental_yield=0.4,
    limit=10,
))

# Get scheme rules for expert system
schemes = get_government_schemes()
```

Run standalone demo: `python3 -m property_advisor.modules.knowledge_graph`

---

## For Person 3 (Expert System + Bayesian Risk)

**Import these from `property_advisor.modules`:**
- `SchemeType`, `GovernmentScheme`, `StampDutyRule` — scheme definitions
- `get_government_schemes()`, `get_stamp_duty_rules()` — hardcoded rules to encode in YAML
- `UserProfile` — user input structure (age, income, savings, preferences)
- `EligibilityResult` — output structure for eligibility checks
- `RiskAssessment` — output structure for Bayesian risk scoring
- `MacroIndicator` — for accessing cash rate/CPI in risk model

**The KG can feed the Bayesian network:**
```python
# Get recent cash rate for risk model
cash_rates = kg.get_macro_indicators("cash_rate", start_date="2024-01-01")
latest_rate = cash_rates[-1]["value"]  # 4.1%

# Get CPI for inflation risk
cpi = kg.get_macro_indicators("cpi", start_date="2024-01-01")
latest_yoy = cpi[-1]["yoy_inflation"]  # 4.1%
```

**Scheme YAML mapping** — the `GovernmentScheme` dataclass fields map directly to Person 3's `scheme_rules.yaml`:
- `min_age` → age rule
- `max_income_single` / `max_income_couple` → income limits
- `min_deposit_pct` / `max_deposit_pct` → deposit range
- `max_property_price[state]` → price cap per state
- `new_property_only` → property eligibility filter
- `grant_amount[state]` → FHOG dollar amounts

---

## Dependencies
- `networkx` (install: `pip install networkx`)
- `pandas` (already installed by aaron)
