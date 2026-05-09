import yaml

from .schemas import (
    UserProfile,
    EligibilityResult,
    SchemeType,
)


class ExpertSystem:
    def __init__(self):
        with open("config/government_rules.yaml", "r") as file:
            self.rules = yaml.safe_load(file)

    def _deposit_percent(self, user: UserProfile):
        if user.max_budget <= 0:
            return 0
        return (user.savings / user.max_budget) * 100

    def _total_income(self, user: UserProfile):
        return user.annual_income + (user.partner_income or 0)

    def check_fhbg(self, user: UserProfile):
        deposit_percent = self._deposit_percent(user)
        rule = self.rules["FHBG"]

        if (
            user.age >= rule["min_age"] and
            user.is_first_home_buyer and
            not user.has_owned_property_last_10_years and
            deposit_percent >= rule["min_deposit_percent"] and
            deposit_percent <= rule["max_deposit_percent"]
        ):
            return EligibilityResult(
                scheme=SchemeType.FHBG,
                eligible=True,
                reason="Eligible for FHBG"
            )

        return EligibilityResult(
            scheme=SchemeType.FHBG,
            eligible=False,
            reason="Not eligible for FHBG"
        )

    def check_help_to_buy(self, user: UserProfile):
        deposit_percent = self._deposit_percent(user)
        total_income = self._total_income(user)
        rule = self.rules["HELP_TO_BUY"]

        if (
            user.age >= rule["min_age"] and
            user.is_first_home_buyer and
            not user.has_owned_property_last_10_years and
            deposit_percent >= rule["min_deposit_percent"] and
            total_income <= rule["max_income"]
        ):
            return EligibilityResult(
                scheme=SchemeType.HELP_TO_BUY,
                eligible=True,
                reason="Eligible for Help to Buy"
            )

        return EligibilityResult(
            scheme=SchemeType.HELP_TO_BUY,
            eligible=False,
            reason="Not eligible for Help to Buy"
        )

    def check_fhog(self, user: UserProfile):
        rule = self.rules["FHOG"]

        if (
            user.age >= rule["min_age"] and
            user.is_first_home_buyer and
            not user.has_owned_property_last_10_years and
            user.is_new_property == rule["requires_new_property"]
        ):
            return EligibilityResult(
                scheme=SchemeType.FHOG,
                eligible=True,
                reason="Eligible for FHOG because user is buying a new property"
            )

        return EligibilityResult(
            scheme=SchemeType.FHOG,
            eligible=False,
            reason="Not eligible for FHOG because FHOG usually requires a new property"
        )

    def check_stamp_duty(self, user: UserProfile):
        state = user.preferred_states[0]
        threshold = self.rules["STAMP_DUTY"].get(state, 0)

        if (
            user.age >= 18 and
            user.is_first_home_buyer and
            user.max_budget <= threshold
        ):
            return EligibilityResult(
                scheme=SchemeType.STAMP_DUTY_EXEMPTION,
                eligible=True,
                reason=f"Eligible for stamp duty exemption in {state}"
            )

        return EligibilityResult(
            scheme=SchemeType.STAMP_DUTY_EXEMPTION,
            eligible=False,
            reason=f"Not eligible for stamp duty exemption in {state}"
        )

    def check_all_eligibility(self, user: UserProfile):
        return [
            self.check_fhbg(user),
            self.check_help_to_buy(user),
            self.check_fhog(user),
            self.check_stamp_duty(user),
        ]