from property_advisor.modules.expert_system import ExpertSystem
from property_advisor.modules.schemas import UserProfile


def test_fhbg_eligibility():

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

    expert = ExpertSystem()

    result = expert.check_fhbg(user)

    assert result.eligible is True