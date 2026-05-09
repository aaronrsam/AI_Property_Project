from property_advisor.modules.risk_assessor import RiskAssessor
from property_advisor.modules.schemas import UserProfile


def test_risk_level():

    user = UserProfile(
        age=25,
        annual_income=85000,
        partner_income=None,
        savings=60000,
        is_first_home_buyer=True,
        has_owned_property_last_10_years=False,
        preferred_states=["NSW"],
        preferred_property_types=["APARTMENT"],
        max_budget=700000,
        min_bedrooms=2,
        is_new_property=False
    )

    risk = RiskAssessor()

    result = risk.assess_risk(user)

    assert result.overall_risk_level in ["Low", "Medium", "High"]


def test_sensitivity_analysis():

    user = UserProfile(
        age=25,
        annual_income=85000,
        partner_income=None,
        savings=60000,
        is_first_home_buyer=True,
        has_owned_property_last_10_years=False,
        preferred_states=["NSW"],
        preferred_property_types=["APARTMENT"],
        max_budget=700000,
        min_bedrooms=2,
        is_new_property=False
    )

    risk = RiskAssessor()

    results = risk.sensitivity_analysis(user)

    assert results["low_rate_low_cpi"].overall_risk_level == "Low"