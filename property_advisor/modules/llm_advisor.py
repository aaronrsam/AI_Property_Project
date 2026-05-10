"""
LLM Advisor module for the AI Property Investment Advisor.

Provides AI-generated property investment advice using Google's Gemma 2B
model via HuggingFace Transformers, with a template-based fallback when
the model is unavailable.

Requires:
    - HF_TOKEN environment variable (accept Gemma terms at huggingface.co/google/gemma-2b)
    - ~4.7 GB RAM for bfloat16 inference

If the model fails to load, all functions return template-based responses.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

# Load HF_TOKEN from .env if python-dotenv is available
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

_pipe: Any = None
_load_attempted: bool = False


# ============================================================
# Gemma 2B Loading
# ============================================================


def _load_gemma() -> Any:
    """Lazy-load Gemma 2B pipeline. Returns pipeline or None on failure."""
    global _pipe, _load_attempted

    if _load_attempted:
        return _pipe if _pipe else None

    _load_attempted = True

    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        print("[LLM Advisor] No HF_TOKEN found — using template fallback")
        _pipe = False
        return None

    try:
        import torch
        from transformers import pipeline

        print("[LLM Advisor] Loading TinyLlama/TinyLlama-1.1B-Chat-v1.0 (Gemma alternative) ...")
        _pipe = pipeline(
            "text-generation",
            model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
        )
        print("[LLM Advisor] LLM loaded successfully")
        return _pipe
    except Exception as e:
        print(f"[LLM Advisor] Failed to load LLM: {e}")
        print("[LLM Advisor] Falling back to template responses")
        _pipe = False
        return None


def _call_gemma(prompt: str, max_tokens: int = 512) -> Optional[str]:
    """Call Gemma 2B with a prompt. Returns generated text or None."""
    pipe = _load_gemma()
    if pipe is None:
        return None

    try:
        result = pipe(prompt, max_new_tokens=max_tokens, do_sample=False)
        generated = result[0]["generated_text"]
        # Strip the prompt from the output
        response = generated[len(prompt) :].strip()
        return response if response else None
    except Exception as e:
        print(f"[LLM Advisor] Generation error: {e}")
        return None


# ============================================================
# Prompt Building
# ============================================================


def _build_advice_prompt(results: Dict[str, Any]) -> str:
    """Build a structured prompt from module outputs for the advisor."""
    sections = []
    sections.append(
        "You are an expert Australian property investment advisor specialising "
        "in first-home buyers. Provide personalised, actionable advice based on "
        "the following analysis.\n"
    )

    # User profile
    profile = results.get("user_profile", {})
    if profile:
        sections.append("## Buyer Profile")
        sections.append(f"- Age: {profile.get('age', 'N/A')}")
        sections.append(f"- Annual Income: ${profile.get('annual_income', 0):,.0f}")
        if profile.get("partner_income"):
            sections.append(f"- Partner Income: ${profile['partner_income']:,.0f}")
        sections.append(f"- Savings: ${profile.get('savings', 0):,.0f}")
        sections.append(f"- Max Budget: ${profile.get('max_budget', 0):,.0f}")
        sections.append(
            f"- First Home Buyer: {'Yes' if profile.get('is_first_home_buyer') else 'No'}"
        )
        sections.append(f"- Preferred States: {', '.join(profile.get('preferred_states', []))}")
        sections.append("")

    # Price prediction
    pred = results.get("prediction", {})
    if pred:
        sections.append("## Price Prediction")
        sections.append(f"- Predicted Price: ${pred.get('predicted_price', 0):,.0f}")
        sections.append(f"- Model Used: {pred.get('model_used', 'N/A')}")
        sections.append("")

    # Eligibility
    eligibility = results.get("eligibility", {})
    if eligibility:
        sections.append("## Government Scheme Eligibility")
        for scheme, info in eligibility.items():
            status = "✅ Eligible" if info.get("eligible") else "❌ Not Eligible"
            sections.append(f"- {scheme}: {status} — {info.get('reason', '')}")
        sections.append("")

    # Risk
    risk = results.get("risk", {})
    if risk:
        sections.append("## Risk Assessment")
        sections.append(f"- Overall Risk Level: {risk.get('overall_risk_level', 'N/A')}")
        sections.append(
            f"- Affordability Stress: {risk.get('affordability_stress', 'N/A')}"
        )
        sections.append("")

    # Suburb recommendations
    suburbs = results.get("top_suburbs", [])
    if suburbs:
        sections.append("## Top Recommended Suburbs")
        for s in suburbs[:5]:
            sections.append(
                f"- {s.get('suburb', '')} ({s.get('state', '')}) — "
                f"Median ${s.get('median_price', 0):,.0f}"
            )
        sections.append("")

    sections.append(
        "Based on this analysis, provide a comprehensive summary with:\n"
        "1. Key takeaways for this buyer\n"
        "2. Which government schemes to pursue\n"
        "3. Investment strategy recommendation\n"
        "4. Risk mitigation suggestions\n"
        "5. Next steps\n"
    )

    return "\n".join(sections)


def _build_chat_prompt(context: str, user_message: str) -> str:
    """Build a prompt for the chat interface."""
    return (
        "You are an expert Australian property investment advisor. "
        "A first-home buyer has received the following analysis and has a follow-up question.\n\n"
        f"## Analysis Context\n{context}\n\n"
        f"## User Question\n{user_message}\n\n"
        "Provide a helpful, concise answer:\n"
    )


# ============================================================
# Template Fallback Responses
# ============================================================


def _template_advice(results: Dict[str, Any]) -> str:
    """Generate a template-based advisory response when LLM is unavailable."""
    profile = results.get("user_profile", {})
    pred = results.get("prediction", {})
    eligibility = results.get("eligibility", {})
    risk = results.get("risk", {})
    suburbs = results.get("top_suburbs", [])

    lines = []
    lines.append("## 🏠 Property Investment Advisor Summary\n")

    # Price insight
    predicted = pred.get("predicted_price", 0)
    budget = profile.get("max_budget", 0)
    if predicted and budget:
        if predicted <= budget:
            lines.append(
                f"**Great news!** The predicted price of **${predicted:,.0f}** is within "
                f"your budget of ${budget:,.0f}. You have strong purchasing power in your "
                f"target market.\n"
            )
        else:
            lines.append(
                f"**Note:** The predicted price of **${predicted:,.0f}** exceeds your "
                f"budget of ${budget:,.0f}. Consider expanding your search to more "
                f"affordable suburbs or adjusting your property type preferences.\n"
            )

    # Eligibility summary
    eligible_schemes = [
        name for name, info in eligibility.items() if info.get("eligible")
    ]
    if eligible_schemes:
        lines.append(
            f"**You qualify for {len(eligible_schemes)} government scheme(s):** "
            f"{', '.join(eligible_schemes)}. These can significantly reduce your "
            f"upfront costs through grants, deposit support, or stamp duty savings.\n"
        )
    else:
        lines.append(
            "Based on your profile, you may not currently qualify for the major "
            "first-home buyer schemes. Consider consulting a mortgage broker for "
            "personalised eligibility assessment.\n"
        )

    # Risk insight
    risk_level = risk.get("overall_risk_level", "Medium")
    lines.append(f"**Risk Level: {risk_level}**\n")
    if risk_level == "Low":
        lines.append(
            "Your investment profile shows low risk. Market conditions and your "
            "financial position are well-aligned for property purchase.\n"
        )
    elif risk_level == "High":
        lines.append(
            "Your profile indicates elevated risk. Consider building additional "
            "savings, waiting for more favourable interest rate conditions, or "
            "targeting lower-priced suburbs to reduce financial stress.\n"
        )
    else:
        lines.append(
            "Your investment carries moderate risk. Ensure you maintain an emergency "
            "fund of at least 3-6 months' expenses after purchase.\n"
        )

    # Top suburbs
    if suburbs:
        lines.append("**Recommended suburbs to explore:**")
        for s in suburbs[:3]:
            lines.append(
                f"- **{s.get('suburb', '')}** ({s.get('state', '')}) — "
                f"Median price ${s.get('median_price', 0):,.0f}"
            )
        lines.append("")

    # Next steps
    lines.append("### Next Steps")
    lines.append("1. Get pre-approval from a lender to confirm borrowing capacity")
    lines.append("2. Apply for eligible government schemes before property search")
    lines.append("3. Engage a buyer's agent in your target suburbs")
    lines.append("4. Consider building inspections and strata reports for shortlisted properties")
    lines.append("5. Use the chat feature below to ask specific questions about your situation")

    return "\n".join(lines)


def _template_chat_response(user_message: str, results: Dict[str, Any]) -> str:
    """Generate a template-based chat response."""
    msg_lower = user_message.lower()

    if any(w in msg_lower for w in ["grant", "scheme", "fhog", "fhbg", "stamp", "help to buy"]):
        eligibility = results.get("eligibility", {})
        eligible = [n for n, i in eligibility.items() if i.get("eligible")]
        if eligible:
            return (
                f"Based on your profile, you qualify for: **{', '.join(eligible)}**.\n\n"
                "The First Home Buyer Guarantee (FHBG) lets you buy with just a 5% deposit "
                "without paying Lenders Mortgage Insurance. The FHOG provides a $10,000 grant "
                "for new properties. I'd recommend checking the official Housing Australia "
                "website for the latest application details."
            )
        return (
            "Based on your current profile, you may not qualify for the major schemes. "
            "Key requirements include being 18+, not having owned property in the last 10 years, "
            "and meeting income thresholds. Consider reviewing your eligibility with a broker."
        )

    if any(w in msg_lower for w in ["risk", "safe", "danger", "risky"]):
        risk = results.get("risk", {})
        return (
            f"Your overall risk level is **{risk.get('overall_risk_level', 'Medium')}**.\n\n"
            "Key risk factors include interest rate movements, your income stability relative to "
            "mortgage repayments, and local market conditions. To reduce risk, consider maintaining "
            "a larger deposit, choosing suburbs with strong rental yields as a safety net, and "
            "ensuring your repayments don't exceed 30% of your gross income."
        )

    if any(w in msg_lower for w in ["suburb", "where", "area", "location"]):
        suburbs = results.get("top_suburbs", [])
        if suburbs:
            recs = "\n".join(
                f"- **{s.get('suburb', '')}** ({s.get('state', '')}) — ${s.get('median_price', 0):,.0f}"
                for s in suburbs[:5]
            )
            return f"Here are the top recommended suburbs based on your preferences:\n\n{recs}\n\nThese are ranked by a combination of affordability, rental yield, and market liquidity."
        return "I'd recommend exploring suburbs in your preferred states that align with your budget. Consider factors like proximity to transport, schools, and employment hubs."

    if any(w in msg_lower for w in ["price", "cost", "afford", "budget", "expensive"]):
        pred = results.get("prediction", {})
        return (
            f"The predicted price for your target property is **${pred.get('predicted_price', 0):,.0f}**.\n\n"
            "This is based on recent sales data, property characteristics, and market trends. "
            "Keep in mind that actual prices can vary by ±10-15% depending on specific property "
            "condition, exact location, and timing. Always get a professional valuation before making an offer."
        )

    # Default response
    return (
        "That's a great question! As a first-home buyer in Australia, I'd recommend:\n\n"
        "1. **Start with government schemes** — check your eligibility for FHBG, FHOG, and Help to Buy\n"
        "2. **Get pre-approved** — understand your true borrowing capacity\n"
        "3. **Research suburbs carefully** — look at median prices, rental yields, and growth trends\n"
        "4. **Budget for extras** — stamp duty, legal fees, inspections, and moving costs\n"
        "5. **Don't rush** — the right property at the right price is worth waiting for\n\n"
        "Feel free to ask about specific schemes, suburbs, or your risk profile!"
    )


# ============================================================
# Public API
# ============================================================


def get_advice(results: Dict[str, Any]) -> str:
    """Get property investment advice from LLM or template fallback.

    Args:
        results: Dict containing user_profile, prediction, eligibility,
                 risk, and top_suburbs data from other modules.

    Returns:
        Advisory text (markdown formatted).
    """
    prompt = _build_advice_prompt(results)
    llm_response = _call_gemma(prompt)
    if llm_response:
        return llm_response
    return _template_advice(results)


def chat_response(context: str, user_message: str, results: Dict[str, Any]) -> str:
    """Get a chat response from LLM or template fallback.

    Args:
        context: Summary of the analysis results for context.
        user_message: The user's chat message.
        results: Full results dict for template fallback.

    Returns:
        Response text.
    """
    prompt = _build_chat_prompt(context, user_message)
    llm_response = _call_gemma(prompt, max_tokens=256)
    if llm_response:
        return llm_response
    return _template_chat_response(user_message, results)


def build_results_context(results: Dict[str, Any]) -> str:
    """Build a condensed context string from results for chat prompts."""
    parts = []
    profile = results.get("user_profile", {})
    if profile:
        parts.append(
            f"Buyer: age {profile.get('age')}, income ${profile.get('annual_income', 0):,.0f}, "
            f"savings ${profile.get('savings', 0):,.0f}, budget ${profile.get('max_budget', 0):,.0f}"
        )

    pred = results.get("prediction", {})
    if pred:
        parts.append(f"Predicted price: ${pred.get('predicted_price', 0):,.0f}")

    eligibility = results.get("eligibility", {})
    eligible = [n for n, i in eligibility.items() if i.get("eligible")]
    if eligible:
        parts.append(f"Eligible schemes: {', '.join(eligible)}")

    risk = results.get("risk", {})
    if risk:
        parts.append(f"Risk level: {risk.get('overall_risk_level', 'N/A')}")

    return "; ".join(parts)
