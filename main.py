import streamlit as st
import pandas as pd
import joblib

from property_advisor.modules.llm_advisor import generate_advice


st.set_page_config(
    page_title="AI Property Investment Advisor",
    layout="wide"
)


st.markdown("""
<style>
.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
}

div[data-testid="stVerticalBlock"] > div {
    gap: 0.45rem;
}

div[data-testid="stForm"] {
    padding: 1rem;
}

.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 3em;
    font-size: 16px;
}

h1, h2, h3 {
    margin-bottom: 0.3rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = joblib.load("models/trained/best_price_model.pkl")
    model_features = joblib.load("models/trained/model_features.pkl")
    return model, model_features


@st.cache_data
def load_property_data():
    return pd.read_csv("data/processed/property_features.csv")


model, model_features = load_model()
df = load_property_data()


if "page" not in st.session_state:
    st.session_state.page = "form"

if "results" not in st.session_state:
    st.session_state.results = None

if "show_postcode_popup" not in st.session_state:
    st.session_state.show_postcode_popup = False

if "postcode_error" not in st.session_state:
    st.session_state.postcode_error = ""


def simple_eligibility(age, income, deposit, budget):
    results = {}
    deposit_percent = (deposit / budget) * 100 if budget > 0 else 0

    results["FHBG"] = "Eligible" if age >= 18 and 5 <= deposit_percent <= 20 else "Not eligible"
    results["Help to Buy"] = "Eligible" if age >= 18 and income <= 90000 and deposit_percent >= 2 else "Not eligible"
    results["Stamp Duty"] = "Eligible" if budget <= 800000 else "Not eligible"

    return results


def simple_risk(income, budget, predicted_price):
    affordability_ratio = predicted_price / income if income > 0 else 999

    if predicted_price <= budget and affordability_ratio <= 6:
        return "Low Risk"
    elif predicted_price <= budget and affordability_ratio <= 9:
        return "Moderate Risk"
    else:
        return "High Risk"


def predict_price(state, suburb, postcode, sold_year, sold_month_name, property_type):
    input_df = pd.DataFrame([{
        "state": state,
        "suburb": suburb,
        "postcode": postcode,
        "sold_year": sold_year,
        "sold_month_name": sold_month_name,
        "property_type": property_type
    }])

    input_encoded = pd.get_dummies(input_df, drop_first=True)
    input_encoded = input_encoded.reindex(columns=model_features, fill_value=0)

    return model.predict(input_encoded)[0]


def recommend_suburbs(state, budget):
    suburb_prices = (
        df[df["state"] == state]
        .groupby("suburb")["price"]
        .median()
        .reset_index()
    )

    suburb_prices = suburb_prices[suburb_prices["price"] <= budget]
    suburb_prices = suburb_prices.sort_values("price").head(5)

    return suburb_prices["suburb"].tolist()


def generate_results(
    name,
    age,
    income,
    deposit,
    budget,
    state,
    property_type,
    sold_year,
    sold_month_name,
    suburb,
    postcode
):
    predicted_price = predict_price(
        state,
        suburb,
        postcode,
        sold_year,
        sold_month_name,
        property_type
    )

    eligibility_results = simple_eligibility(age, income, deposit, budget)

    risk_result = simple_risk(income, budget, predicted_price)

    recommended_suburbs = recommend_suburbs(state, budget)

    user_profile = {
        "name": name,
        "income": income,
        "deposit": deposit,
        "state": state,
        "budget": budget
    }

    final_advice = generate_advice(
        user_profile=user_profile,
        eligibility_results=eligibility_results,
        recommended_suburbs=recommended_suburbs,
        predicted_price=predicted_price,
        risk_result=risk_result
    )

    return {
        "name": name,
        "age": age,
        "income": income,
        "deposit": deposit,
        "budget": budget,
        "state": state,
        "property_type": property_type,
        "sold_year": sold_year,
        "sold_month_name": sold_month_name,
        "suburb": suburb,
        "postcode": postcode,
        "predicted_price": predicted_price,
        "eligibility_results": eligibility_results,
        "risk_result": risk_result,
        "recommended_suburbs": recommended_suburbs,
        "final_advice": final_advice
    }


st.markdown("""
<h1 style='font-size:42px; margin-bottom:5px;'>
AI-Powered Property Investment Advisor
</h1>
""", unsafe_allow_html=True)


if st.session_state.page == "form":

    st.markdown("## Buyer Profile")

    with st.form("buyer_profile_form"):
        st.markdown("### 1. Buyer Details")

        col1, col2, col3 = st.columns(3)

        with col1:
            name = st.text_input("Name", "Shreeya")
            age = st.number_input("Age", min_value=18, max_value=80, value=25)
            income = st.number_input(
                "Annual Income (AUD)",
                min_value=0,
                value=85000,
                step=5000
            )

        with col2:
            deposit = st.number_input(
                "Deposit Amount (AUD)",
                min_value=0,
                value=60000,
                step=5000
            )
            budget = st.number_input(
                "Maximum Budget (AUD)",
                min_value=50000,
                value=750000,
                step=50000
            )
            state = st.selectbox(
                "Preferred State",
                sorted(df["state"].unique())
            )

        with col3:
            property_type = st.selectbox(
                "Property Type",
                sorted(df["property_type"].unique())
            )
            sold_year = st.selectbox(
                "Purchase Year",
                sorted(df["sold_year"].unique(), reverse=True)
            )
            sold_month_name = st.selectbox(
                "Purchase Month",
                sorted(df["sold_month_name"].unique())
            )

        st.markdown("### 2. Property Location")

        col4, col5 = st.columns(2)

        with col4:
            suburbs_for_state = sorted(df[df["state"] == state]["suburb"].unique())
            suburb = st.selectbox("Preferred Suburb", suburbs_for_state)

        with col5:
            valid_postcodes = (
                df[
                    (df["state"] == state) &
                    (df["suburb"] == suburb) &
                    (df["postcode"] > 0)
                ]["postcode"]
                .dropna()
                .astype(int)
                .unique()
            )

            valid_postcodes = sorted(valid_postcodes)

            postcode = st.number_input(
                "Postcode",
                min_value=1,
                value=int(valid_postcodes[0]) if len(valid_postcodes) > 0 else 2000,
                step=1
            )

            if len(valid_postcodes) > 0 and int(postcode) not in valid_postcodes:
                postcode_valid = False
                postcode_error_message = (
                    f"This postcode does not match {suburb}. "
                    f"Valid postcodes include: {', '.join(map(str, valid_postcodes[:8]))}"
                )
            else:
                postcode_valid = True
                postcode_error_message = ""

        c1, c2, c3 = st.columns([1, 2, 1])

        with c2:
            submitted = st.form_submit_button(
                "Generate Property Advice",
                use_container_width=True
            )

        if submitted and postcode_valid:
            st.session_state.results = generate_results(
                name=name,
                age=age,
                income=income,
                deposit=deposit,
                budget=budget,
                state=state,
                property_type=property_type,
                sold_year=sold_year,
                sold_month_name=sold_month_name,
                suburb=suburb,
                postcode=postcode
            )

            st.session_state.page = "results"
            st.rerun()

        elif submitted and not postcode_valid:
            st.session_state.postcode_error = postcode_error_message
            st.session_state.show_postcode_popup = True
            st.rerun()

    if st.session_state.get("show_postcode_popup", False):

        @st.dialog("Invalid Postcode")
        def postcode_popup():
            st.error(st.session_state.postcode_error)

            if st.button("OK"):
                st.session_state.show_postcode_popup = False
                st.rerun()

        postcode_popup()


elif st.session_state.page == "results":

    results = st.session_state.results

    top_left, top_right = st.columns([5, 1])

    with top_left:
        st.markdown("## AI Advisor Results")

    with top_right:
        if st.button("Edit Details"):
            st.session_state.page = "form"
            st.rerun()

    st.caption(
        f"Profile: {results['name']} | "
        f"{results['state']} | {results['suburb']} | "
        f"{results['property_type']} | {results['sold_year']} | "
        f"{results['sold_month_name']} | Postcode: {results['postcode']}"
    )

    with st.container(border=True):
        col6, col7, col8 = st.columns(3)

        with col6:
            st.metric(
                "Predicted Market Price",
                f"${results['predicted_price']:,.0f}"
            )

        with col7:
            st.metric(
                "Buyer Budget",
                f"${results['budget']:,.0f}"
            )

        with col8:
            st.metric(
                "Risk Level",
                results["risk_result"]
            )

        if results["predicted_price"] > results["budget"]:
            st.warning(
                "The predicted market price is higher than the buyer's budget, indicating affordability pressure."
            )
            st.toast(
                "The predicted market price is higher than the buyer's budget.",
                icon="⚠️"
            )
        else:
            st.success(
                "The predicted market price is within the buyer's stated budget."
            )
            st.toast(
                "The predicted market price is within the buyer's stated budget.",
                icon="✅"
            )

    with st.container(border=True):
        st.subheader("Government Scheme Eligibility")
        st.table(
            pd.DataFrame(
                results["eligibility_results"].items(),
                columns=["Scheme", "Result"]
            )
        )

    with st.container(border=True):
        st.subheader("Recommended Suburbs Within Budget")

        if results["recommended_suburbs"]:
            st.write(", ".join(results["recommended_suburbs"]))
        else:
            st.write("No suburbs found within the selected budget.")

    with st.container(border=True):
        st.subheader("Final AI Advisor Response")
        st.text(results["final_advice"])

    with st.container(border=True):
        st.header("Model Evaluation Evidence")

        st.caption(
            "These graphs are static model evaluation outputs from training/testing. "
            "They do not change for each user input."
        )

        g1, g2, g3 = st.columns([1, 1.25, 1])

        with g1:
            st.subheader("Model Comparison")
            st.image("evaluation/model_comparison_rmse.png", use_container_width=True)

        with g2:
            st.subheader("Feature Importance")
            st.image("evaluation/feature_importance.png", use_container_width=True)

        with g3:
            st.subheader("Actual vs Predicted")
            st.image("evaluation/actual_vs_predicted.png", use_container_width=True)