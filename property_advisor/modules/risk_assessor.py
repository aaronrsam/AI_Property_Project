from .schemas import UserProfile, RiskAssessment

try:
    from pgmpy.models import DiscreteBayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    PGMPY_AVAILABLE = True
except ImportError:
    PGMPY_AVAILABLE = False


class RiskAssessor:

    def __init__(self):
        self.model = None
        self.inference = None

        if PGMPY_AVAILABLE:
            self._build_bayesian_network()

    def _build_bayesian_network(self):
        """
        Bayesian Network DAG:

        InterestRateRisk  ---> AffordabilityStress ---> InvestmentRisk
        IncomeStability  ---> AffordabilityStress
        MarketCondition  ---------------------------> InvestmentRisk
        """

        self.model = DiscreteBayesianNetwork([
            ("InterestRateRisk", "AffordabilityStress"),
            ("IncomeStability", "AffordabilityStress"),
            ("AffordabilityStress", "InvestmentRisk"),
            ("MarketCondition", "InvestmentRisk"),
        ])

        cpd_interest = TabularCPD(
            variable="InterestRateRisk",
            variable_card=2,
            values=[[0.6], [0.4]],
            state_names={"InterestRateRisk": ["Low", "High"]}
        )

        cpd_income = TabularCPD(
            variable="IncomeStability",
            variable_card=2,
            values=[[0.7], [0.3]],
            state_names={"IncomeStability": ["Stable", "Unstable"]}
        )

        cpd_market = TabularCPD(
            variable="MarketCondition",
            variable_card=2,
            values=[[0.6], [0.4]],
            state_names={"MarketCondition": ["Stable", "Volatile"]}
        )

        cpd_affordability = TabularCPD(
            variable="AffordabilityStress",
            variable_card=2,
            values=[
                [0.85, 0.60, 0.55, 0.25],
                [0.15, 0.40, 0.45, 0.75],
            ],
            evidence=["InterestRateRisk", "IncomeStability"],
            evidence_card=[2, 2],
            state_names={
                "AffordabilityStress": ["Low", "High"],
                "InterestRateRisk": ["Low", "High"],
                "IncomeStability": ["Stable", "Unstable"],
            }
        )

        cpd_investment = TabularCPD(
            variable="InvestmentRisk",
            variable_card=3,
            values=[
                [0.75, 0.45, 0.35, 0.10],
                [0.20, 0.40, 0.45, 0.35],
                [0.05, 0.15, 0.20, 0.55],
            ],
            evidence=["AffordabilityStress", "MarketCondition"],
            evidence_card=[2, 2],
            state_names={
                "InvestmentRisk": ["Low", "Medium", "High"],
                "AffordabilityStress": ["Low", "High"],
                "MarketCondition": ["Stable", "Volatile"],
            }
        )

        self.model.add_cpds(
            cpd_interest,
            cpd_income,
            cpd_market,
            cpd_affordability,
            cpd_investment,
        )

        self.model.check_model()
        self.inference = VariableElimination(self.model)

    def _income_stability(self, user: UserProfile):
        total_income = user.annual_income + (user.partner_income or 0)

        if total_income >= 90000:
            return "Stable"

        return "Unstable"

    def _interest_rate_risk(self, cash_rate=None):
        if cash_rate is not None and cash_rate >= 4.0:
            return "High"

        return "Low"

    def _market_condition(self, cpi=None):
        if cpi is not None and cpi >= 4.0:
            return "Volatile"

        return "Stable"

    def assess_risk(self, user: UserProfile, suburb="Unknown", cash_rate=None, cpi=None):
        deposit_percent = (user.savings / user.max_budget) * 100

        income_state = self._income_stability(user)
        interest_state = self._interest_rate_risk(cash_rate)
        market_state = self._market_condition(cpi)

        if PGMPY_AVAILABLE and self.inference is not None:
            result = self.inference.query(
                variables=["InvestmentRisk"],
                evidence={
                    "InterestRateRisk": interest_state,
                    "IncomeStability": income_state,
                    "MarketCondition": market_state,
                },
                show_progress=False
            )

            probabilities = result.values
            risk_labels = ["Low", "Medium", "High"]
            highest_index = probabilities.argmax()
            risk_level = risk_labels[highest_index]

            risk_score = round(float(probabilities[2]) * 100, 2)

        else:
            risk_score = 0

            if user.annual_income < 70000:
                risk_score += 2

            if deposit_percent < 10:
                risk_score += 2

            if user.max_budget > 1000000:
                risk_score += 3

            if risk_score <= 2:
                risk_level = "Low"
            elif risk_score <= 5:
                risk_level = "Medium"
            else:
                risk_level = "High"

        return RiskAssessment(
            suburb=suburb,
            state=user.preferred_states[0],
            price_volatility=risk_score,
            rental_vacancy_risk=market_state,
            affordability_stress=deposit_percent,
            overall_risk_level=risk_level
        )

    def sensitivity_analysis(self, user: UserProfile):
        low_rate = self.assess_risk(user, cash_rate=2.0, cpi=3.0)
        high_rate = self.assess_risk(user, cash_rate=5.0, cpi=5.0)

        return {
            "low_rate_low_cpi": low_rate,
            "high_rate_high_cpi": high_rate,
        }