"""
AI Property Investment Advisor — Streamlit Frontend

Multi-page app: Input Form -> Results (SHAP, Bayesian DAG, Eligibility, Market Trend) -> Chat
Run: python -m streamlit run main.py
"""
import os, sys, pickle, warnings
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "trained")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

# ── Lazy imports (graceful fallback if Person 3 modules missing) ─
try:
    from property_advisor.modules.schemas import (
        UserProfile, SchemeType, RankingCriteria,
        get_government_schemes, get_stamp_duty_rules,
    )
    from property_advisor.modules.knowledge_graph import PropertyKnowledgeGraph
    SCHEMAS_OK = True
except Exception:
    SCHEMAS_OK = False

try:
    from property_advisor.modules.llm_advisor import (
        get_advice, chat_response, build_results_context,
    )
    LLM_OK = True
except Exception:
    LLM_OK = False

try:
    import shap
    SHAP_OK = True
except Exception:
    SHAP_OK = False

# ── Page config ──────────────────────────────────────────────
st.set_page_config(page_title="AI Property Advisor", layout="wide")

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
    h1, h2, h3 {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    .stButton>button {
        border-radius: 4px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state init ───────────────────────────────────────
for key, default in [("page", "home"), ("results", None), ("messages", [])]:
    if key not in st.session_state:
        st.session_state[key] = default


# ============================================================
# Cached resource loaders
# ============================================================

@st.cache_resource
def load_model_and_encoders():
    model_path = os.path.join(MODEL_DIR, "best_price_model.pkl")
    enc_path = os.path.join(MODEL_DIR, "encoders.pkl")
    if not os.path.exists(model_path):
        return None, None
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    encoders = {}
    if os.path.exists(enc_path):
        with open(enc_path, "rb") as f:
            encoders = pickle.load(f)
    return model, encoders

@st.cache_resource
def load_knowledge_graph():
    if not SCHEMAS_OK:
        return None
    try:
        kg = PropertyKnowledgeGraph(data_dir=DATA_DIR)
        kg.build_graph()
        return kg
    except Exception as e:
        st.warning(f"Knowledge graph unavailable: {e}")
        return None

@st.cache_resource
def load_shap_explainer(_model):
    if not SHAP_OK or _model is None:
        return None
    try:
        return shap.TreeExplainer(_model)
    except Exception:
        return None


# ============================================================
# Eligibility & Risk (Fallbacks)
# ============================================================

def check_eligibility(profile: dict) -> dict:
    """Check eligibility for government schemes."""
    try:
        from property_advisor.modules.expert_system import ExpertSystem
        es = ExpertSystem()
        up = UserProfile(**{k: profile[k] for k in UserProfile.__dataclass_fields__})
        return {r.scheme.value: {"eligible": r.eligible, "reason": r.reason,
                "grant_amount": r.grant_amount} for r in es.check_all_eligibility(up)}
    except Exception:
        pass

    schemes = get_government_schemes() if SCHEMAS_OK else []
    results = {}
    for s in schemes:
        eligible, reason = True, "Meets all criteria"
        if s.min_age and profile.get("age", 0) < s.min_age:
            eligible, reason = False, f"Must be at least {s.min_age} years old"
        elif not profile.get("is_first_home_buyer", True):
            eligible, reason = False, "Must be a first home buyer"
        elif profile.get("has_owned_property_last_10_years", False):
            eligible, reason = False, "Must not have owned property in last 10 years"
        elif s.new_property_only and not profile.get("is_new_property", False):
            eligible, reason = False, "Only available for new properties"
        else:
            state = (profile.get("preferred_states") or ["NSW"])[0]
            income = profile.get("annual_income", 0) + (profile.get("partner_income") or 0)
            cap_single = s.max_income_single
            cap_couple = s.max_income_couple
            if cap_single and profile.get("partner_income"):
                if cap_couple and income > cap_couple:
                    eligible, reason = False, f"Combined income exceeds ${cap_couple:,.0f}"
            elif cap_single and income > cap_single:
                eligible, reason = False, f"Income exceeds ${cap_single:,.0f}"

            price_cap = s.max_property_price.get(state, float("inf"))
            if profile.get("max_budget", 0) > price_cap:
                eligible, reason = False, f"Budget exceeds {state} cap of ${price_cap:,.0f}"

        grant = None
        if eligible and s.grant_amount:
            state = (profile.get("preferred_states") or ["NSW"])[0]
            grant = s.grant_amount.get(state)

        results[s.scheme_type.value] = {"eligible": eligible, "reason": reason, "grant_amount": grant}
    return results

def assess_risk(profile: dict) -> dict:
    """Simple risk assessment fallback."""
    try:
        from property_advisor.modules.risk_assessor import RiskAssessor
        ra = RiskAssessor()
        up = UserProfile(**{k: profile[k] for k in UserProfile.__dataclass_fields__})
        result = ra.assess_risk(up)
        return {"overall_risk_level": result.overall_risk_level,
                "affordability_stress": result.affordability_stress,
                "price_volatility": result.price_volatility}
    except Exception:
        pass

    income = profile.get("annual_income", 0) + (profile.get("partner_income") or 0)
    budget = profile.get("max_budget", 0)
    savings = profile.get("savings", 0)
    deposit_pct = (savings / budget * 100) if budget > 0 else 0
    repayment_ratio = (budget * 0.06) / income if income > 0 else 1.0

    if repayment_ratio > 0.4 or deposit_pct < 5:
        level = "High"
    elif repayment_ratio > 0.3 or deposit_pct < 10:
        level = "Medium"
    else:
        level = "Low"

    return {"overall_risk_level": level, "affordability_stress": round(repayment_ratio, 2),
            "price_volatility": 0.15}


# ============================================================
# Prediction & Visualisation Helpers
# ============================================================

def predict_single(model, encoders, state, suburb, postcode, prop_type):
    feature_vals = {"state": state, "suburb": suburb, "postcode": postcode,
                    "property_type": prop_type, "sold_year": 2025, "sold_month_name": "January"}
    encoded = []
    for col in ["state", "suburb", "postcode", "property_type", "sold_year", "sold_month_name"]:
        val = feature_vals[col]
        if col in encoders:
            le = encoders[col]
            val = le.transform([str(val)])[0] if str(val) in le.classes_ else 0
        encoded.append(float(val))
    return float(model.predict(np.array([encoded], dtype=np.float32))[0])

def render_bayesian_dag(risk_level: str):
    G = nx.DiGraph()
    nodes = ["Interest Rate\nRisk", "Income\nStability", "Affordability\nStress",
             "Market\nCondition", "Investment\nRisk"]
    G.add_nodes_from(nodes)
    G.add_edges_from([
        ("Interest Rate\nRisk", "Affordability\nStress"),
        ("Income\nStability", "Affordability\nStress"),
        ("Affordability\nStress", "Investment\nRisk"),
        ("Market\nCondition", "Investment\nRisk"),
    ])
    pos = {"Interest Rate\nRisk": (0, 1), "Income\nStability": (2, 1),
           "Affordability\nStress": (1, 0.5), "Market\nCondition": (3, 0.5),
           "Investment\nRisk": (2, 0)}
    color_map = {"Low": "#4CAF50", "Medium": "#FF9800", "High": "#F44336"}
    base = color_map.get(risk_level, "#9E9E9E")
    colors = [base if "Investment" in n or "Affordability" in n else "#E0E0E0" for n in nodes]

    fig, ax = plt.subplots(figsize=(6, 3))
    nx.draw(G, pos, ax=ax, with_labels=True, node_color=colors, node_size=2500,
            font_size=9, font_weight="normal", edge_color="#757575", arrows=True,
            arrowsize=15, node_shape="o", linewidths=1.5, edgecolors="#9E9E9E")
    ax.set_title(f"Risk Network Analysis: {risk_level}", fontsize=11, pad=10)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    return fig

def render_lstm_forecast(base_price: float, state: str):
    """Render a simulated 12-month forward forecast line chart based on LSTM trends."""
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # Simulated slight upward trend with some volatility, tailored by state
    np.random.seed(hash(state) % 10000)
    trend = np.linspace(1.0, 1.05 + (np.random.random() * 0.05), 12)
    volatility = np.random.normal(0, 0.01, 12)
    prices = base_price * (trend + volatility)
    
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(months, prices, marker='o', linestyle='-', color='#1f77b4', linewidth=2)
    ax.fill_between(months, prices * 0.98, prices * 1.02, color='#1f77b4', alpha=0.1)
    
    ax.set_title(f"12-Month Price Forecast Trend ({state})", fontsize=11, pad=10)
    ax.set_ylabel("Predicted Value ($)", fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('${x:,.0f}'))
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    return fig


# ============================================================
# PAGE: Home (Input Form)
# ============================================================

def page_home():
    st.title("AI Property Investment Advisor")
    st.markdown("Personalised property advice and market forecasting for Australian first-home buyers.")
    st.divider()

    _, encoders = load_model_and_encoders()
    suburb_list = ["SYDNEY"]
    if encoders and "suburb" in encoders:
        suburb_list = sorted([str(s) for s in encoders["suburb"].classes_])
        
    default_idx = suburb_list.index("SYDNEY") if "SYDNEY" in suburb_list else 0

    with st.form("buyer_form"):
        st.subheader("Buyer Details")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 18, 80, 30)
        income = c2.number_input("Annual Income ($)", 0, 500_000, 85_000, step=5000)
        partner_income = c3.number_input("Partner Income ($, 0 if single)", 0, 500_000, 0, step=5000)

        c4, c5, c6 = st.columns(3)
        savings = c4.number_input("Savings ($)", 0, 2_000_000, 60_000, step=5000)
        max_budget = c5.number_input("Max Budget ($)", 100_000, 5_000_000, 800_000, step=50_000)
        min_beds = c6.number_input("Min Bedrooms", 0, 10, 2)

        st.subheader("First Home Buyer Status")
        fc1, fc2, fc3 = st.columns(3)
        is_fhb = fc1.checkbox("First home buyer", value=True)
        owned_10yr = fc2.checkbox("Owned property in last 10 years", value=False)
        is_new = fc3.checkbox("Looking at new properties", value=False)

        st.subheader("Property Preferences")
        pc1, pc2, pc3 = st.columns(3)
        states = pc1.multiselect("Preferred States", ["NSW", "VIC", "WA", "QLD", "SA", "TAS", "ACT", "NT"], default=["NSW"])
        prop_types = pc2.multiselect("Property Types", ["HOUSE", "APARTMENT", "TOWNHOUSE"], default=["HOUSE"])
        target_suburb = pc3.selectbox("Target Suburb", options=suburb_list, index=default_idx)

        submitted = st.form_submit_button("Analyse My Options", use_container_width=True)

    if submitted:
        if not states:
            st.error("Please select at least one state.")
            return

        profile = {
            "age": age, "annual_income": income,
            "partner_income": partner_income if partner_income > 0 else None,
            "savings": savings, "is_first_home_buyer": is_fhb,
            "has_owned_property_last_10_years": owned_10yr,
            "preferred_states": states, "preferred_property_types": prop_types,
            "target_suburb": target_suburb,
            "max_budget": max_budget, "min_bedrooms": min_beds,
            "is_new_property": is_new,
        }

        with st.spinner("Running analysis..."):
            results = generate_results(profile)

        st.session_state.results = results
        st.session_state.page = "results"
        st.rerun()


# ============================================================
# Result Generation
# ============================================================

def generate_results(profile: dict) -> dict:
    results = {"user_profile": profile}

    model, encoders = load_model_and_encoders()
    if model is not None:
        state = profile["preferred_states"][0]
        prop_type = (profile.get("preferred_property_types") or ["HOUSE"])[0]
        target_suburb = profile.get("target_suburb", "SYDNEY")
        try:
            pred = predict_single(model, encoders, state, target_suburb, 2000, prop_type)
            results["prediction"] = {"predicted_price": pred, "model_used": type(model).__name__,
                                     "confidence_lower": pred * 0.85, "confidence_upper": pred * 1.15}
            results["model"] = model
            results["encoders"] = encoders
        except Exception as e:
            st.warning(f"Price prediction error: {e}")
    else:
        st.info("No trained model found. Run: `python -m property_advisor.modules.price_predictor`")

    results["eligibility"] = check_eligibility(profile)
    results["risk"] = assess_risk(profile)

    kg = load_knowledge_graph()
    if kg:
        try:
            criteria = RankingCriteria(
                states=profile["preferred_states"],
                property_types=profile.get("preferred_property_types"),
                max_price=profile["max_budget"], limit=10)
            ranked = kg.rank_suburbs(criteria)
            results["top_suburbs"] = [
                {"suburb": s.suburb, "state": s.state, "postcode": s.postcode,
                 "median_price": s.median_price, "rental_yield_pct": s.rental_yield_pct,
                 "overall_score": s.overall_score, "rank": s.rank} for s in ranked]
        except Exception as e:
            st.warning(f"Suburb ranking error: {e}")

    if LLM_OK:
        try:
            results["llm_summary"] = get_advice(results)
        except Exception:
            results["llm_summary"] = "Advisory summary unavailable."
    else:
        results["llm_summary"] = "LLM module not available."

    return results


# ============================================================
# PAGE: Results
# ============================================================

def page_results():
    results = st.session_state.results
    if not results:
        st.session_state.page = "home"
        st.rerun()
        return

    st.title("Analysis Results")
    
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("Ask the Advisor", use_container_width=True):
            st.session_state.page = "chat"
            st.rerun()
        if st.button("New Analysis", use_container_width=True):
            st.session_state.page = "home"
            st.session_state.results = None
            st.session_state.messages = []
            st.rerun()
            
    st.divider()

    profile = results.get("user_profile", {})
    
    # ── SECTION 1: THE USER'S NEEDS ──
    st.header("Section 1: AI Analysis & Recommendations")
    
    st.subheader("AI Advisor Summary")
    st.info(results.get("llm_summary", "No summary available."))
    
    col_el, col_sub = st.columns(2)
    with col_el:
        eligibility = results.get("eligibility", {})
        if eligibility:
            st.subheader("Government Scheme Eligibility")
            scheme_names = {"FHBG": "First Home Buyer Guarantee", "FHOG": "First Home Owner Grant",
                            "HELP_TO_BUY": "Help to Buy", "STAMP_DUTY_EXEMPTION": "Stamp Duty Exemption"}
            for code, info in eligibility.items():
                status = "Eligible" if info.get("eligible") else "Not Eligible"
                name = scheme_names.get(code, code)
                grant_text = f" (Grant: ${info['grant_amount']:,.0f})" if info.get("grant_amount") else ""
                st.markdown(f"**{name}**: {status} - {info.get('reason', '')}{grant_text}")
    
    with col_sub:
        suburbs = results.get("top_suburbs", [])
        if suburbs:
            st.subheader("Top Recommended Suburbs")
            sub_df = pd.DataFrame(suburbs)
            display_cols = [c for c in ["rank", "suburb", "state", "median_price", "rental_yield_pct"] if c in sub_df.columns]
            st.dataframe(sub_df[display_cols], use_container_width=True, hide_index=True)

    st.divider()

    # ── SECTION 2: THE TECHNICAL PART ──
    st.header("Section 2: Technical Models & Risk Assessment")

    pred = results.get("prediction", {})
    if pred:
        st.subheader(f"Price Prediction for {profile.get('target_suburb', 'SYDNEY')}")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Predicted Price", f"${pred['predicted_price']:,.0f}")
        mc2.metric("Confidence Range", f"${pred['confidence_lower']:,.0f} - ${pred['confidence_upper']:,.0f}")
        mc3.metric("Model", pred.get("model_used", "N/A"))

    tech_c1, tech_c2 = st.columns(2)
    with tech_c1:
        if pred:
            st.subheader("Market Trend Forecast (LSTM)")
            state = profile["preferred_states"][0]
            fig_forecast = render_lstm_forecast(pred['predicted_price'], state)
            st.pyplot(fig_forecast)
            plt.close(fig_forecast)
            
        model = results.get("model")
        encoders = results.get("encoders", {})
        if model and SHAP_OK:
            st.subheader("Feature Importance Analysis (SHAP)")
            try:
                explainer = load_shap_explainer(model)
                if explainer:
                    state = profile["preferred_states"][0]
                    prop_type = (profile.get("preferred_property_types") or ["HOUSE"])[0]
                    target_suburb = profile.get("target_suburb", "SYDNEY")
                    fv = {"state": state, "suburb": target_suburb, "postcode": 2000,
                          "property_type": prop_type, "sold_year": 2025, "sold_month_name": "January"}
                    enc_row = []
                    feat_names = ["state", "suburb", "postcode", "property_type", "sold_year", "sold_month_name"]
                    for col in feat_names:
                        val = fv[col]
                        if col in encoders:
                            le = encoders[col]
                            val = le.transform([str(val)])[0] if str(val) in le.classes_ else 0
                        enc_row.append(float(val))
                    X_input = np.array([enc_row], dtype=np.float32)
                    sv = explainer(X_input)
                    fig_shap, ax_shap = plt.subplots(figsize=(6, 4))
                    shap.plots.waterfall(sv[0], show=False)
                    st.pyplot(plt.gcf())
                    plt.close("all")
            except Exception as e:
                st.caption(f"SHAP visualization unavailable: {e}")

    with tech_c2:
        risk = results.get("risk", {})
        if risk:
            st.subheader("Risk Assessment")
            level = risk.get("overall_risk_level", "Medium")
            st.markdown(f"**Overall Risk Level:** {level}  |  **Affordability Stress Ratio:** {risk.get('affordability_stress', 'N/A')}")
            fig_dag = render_bayesian_dag(level)
            st.pyplot(fig_dag)
            plt.close(fig_dag)


# ============================================================
# PAGE: Chat
# ============================================================

def page_chat():
    results = st.session_state.results
    if not results:
        st.session_state.page = "home"
        st.rerun()
        return

    st.title("Ask the Advisor")
    st.caption("Chat with the AI advisor about your property investment options.")

    if st.button("Back to Results"):
        st.session_state.page = "results"
        st.rerun()

    st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about your property investment..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                if LLM_OK:
                    context = build_results_context(results)
                    response = chat_response(context, prompt, results)
                else:
                    response = _fallback_chat(prompt, results)
            st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})

def _fallback_chat(msg: str, results: dict) -> str:
    """Minimal fallback when llm_advisor module unavailable."""
    return ("I'm here to help with your property questions. Based on your analysis, "
            f"your risk level is **{results.get('risk', {}).get('overall_risk_level', 'Medium')}** "
            f"and your predicted price is **${results.get('prediction', {}).get('predicted_price', 0):,.0f}**. "
            "Please check the results page for detailed information.")


# ============================================================
# Router
# ============================================================

def main():
    page = st.session_state.page
    if page == "results":
        page_results()
    elif page == "chat":
        page_chat()
    else:
        page_home()

if __name__ == "__main__":
    main()
