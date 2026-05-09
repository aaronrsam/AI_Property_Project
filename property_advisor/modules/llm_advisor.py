def generate_advice(
    user_profile,
    eligibility_results=None,
    recommended_suburbs=None,
    predicted_price=None,
    risk_result=None,
):
    """
    Generates a clear advisor-style explanation using outputs from:
    - Expert system
    - Knowledge graph
    - ML price predictor
    - Risk assessor

    This is a template-based LLM-style advisor.
    It can later be replaced with Gemma/Ollama if needed.
    """

    name = user_profile.get("name", "User")
    income = user_profile.get("income", "not provided")
    deposit = user_profile.get("deposit", "not provided")
    state = user_profile.get("state", "not provided")
    budget = user_profile.get("budget", "not provided")

    advice = []

    advice.append(f"Property Investment Advice for {name}")
    advice.append("-" * 50)

    advice.append(
        f"Based on the provided profile, the buyer is looking in {state} "
        f"with an income of approximately ${income:,.0f}, a deposit of ${deposit:,.0f}, "
        f"and a budget of around ${budget:,.0f}."
    )

    # Eligibility section
    advice.append("\n1. Government Scheme Eligibility")

    if eligibility_results:
        if isinstance(eligibility_results, dict):
            eligible_schemes = [
                scheme for scheme, result in eligibility_results.items()
                if "eligible" in str(result).lower()
            ]

            if eligible_schemes:
                advice.append(
                    "The buyer may be eligible for the following schemes: "
                    + ", ".join(eligible_schemes)
                    + "."
                )
            else:
                advice.append(
                    "The buyer does not appear to meet the main eligibility conditions "
                    "for the assessed government schemes."
                )
        else:
            advice.append(str(eligibility_results))
    else:
        advice.append(
            "Eligibility results were not available, so government scheme suitability "
            "should be checked separately."
        )

    # Suburb recommendation section
    advice.append("\n2. Recommended Suburbs")

    if recommended_suburbs:
        if isinstance(recommended_suburbs, list):
            suburb_names = []

            for item in recommended_suburbs[:5]:
                if isinstance(item, dict):
                    suburb_names.append(str(item.get("suburb", item)))
                else:
                    suburb_names.append(str(item))

            advice.append(
                "The knowledge graph suggests the following suburbs as potentially suitable: "
                + ", ".join(suburb_names)
                + "."
            )
        else:
            advice.append(str(recommended_suburbs))
    else:
        advice.append(
            "No suburb recommendations were generated at this stage."
        )

    # Price prediction section
    advice.append("\n3. Predicted Property Price")

    if predicted_price is not None:
        advice.append(
            f"The machine learning model predicts an estimated property price of "
            f"approximately ${predicted_price:,.0f}."
        )

        if isinstance(budget, (int, float)):
            if predicted_price <= budget:
                advice.append(
                    "This predicted price appears to be within the buyer's stated budget."
                )
            else:
                advice.append(
                    "This predicted price is above the buyer's stated budget, so the buyer "
                    "may need to consider a higher deposit, alternative suburbs, or lower-priced property types."
                )
    else:
        advice.append(
            "A property price prediction was not available."
        )

    # Risk section
    advice.append("\n4. Investment Risk Assessment")

    if risk_result:
        advice.append(
            "The risk assessment indicates the following result: "
            + str(risk_result)
        )
    else:
        advice.append(
            "Risk assessment was not available. Interest rates, inflation, affordability, "
            "and rental vacancy should be reviewed before making a decision."
        )

    # Final recommendation
    advice.append("\n5. Final Recommendation")

    advice.append(
        "Overall, this advisor should be treated as a decision-support tool rather than "
        "financial advice. The recommendation combines eligibility rules, suburb-level "
        "knowledge representation, machine learning price prediction, and risk indicators. "
        "Before purchasing, the buyer should verify government scheme rules, inspect the property, "
        "compare recent local sales, and seek professional financial guidance."
    )

    return "\n".join(advice)


# Quick test
if __name__ == "__main__":
    sample_user = {
        "name": "Shreeya",
        "income": 85000,
        "deposit": 60000,
        "state": "NSW",
        "budget": 750000
    }

    sample_advice = generate_advice(
        user_profile=sample_user,
        eligibility_results={
            "FHBG": "Eligible",
            "Help to Buy": "Not eligible",
            "Stamp Duty": "Eligible"
        },
        recommended_suburbs=["Liverpool", "Campbelltown", "Penrith"],
        predicted_price=690000,
        risk_result="Moderate Risk"
    )

    print(sample_advice)