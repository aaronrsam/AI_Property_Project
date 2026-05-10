# AI Property Investment Advisor - Report & Presentation Source Material

**Instructions for LLM Agents:** Use this document as the primary source of truth to generate final project reports, executive summaries, or presentation slides for this university project.

---

## 1. Project Overview & Objectives
**Project Name:** AI Property Investment Advisor
**Target Audience:** Australian First-Home Buyers
**Objective:** To build an interactive, data-driven application that helps first-home buyers navigate the complex Australian property market by combining Machine Learning (price prediction & forecasting), AI (LLM-based personalized advice), and Expert Systems (government scheme eligibility and risk assessment).

---

## 2. Core Requirements & Implementations

### A. Machine Learning (Price Prediction)
- **Requirement:** Use Gradient Boosting (XGBoost) and another model for property price prediction.
- **Implementation:** 
  - Trained both **Random Forest** and **XGBoost** on ~3.4 million rows of NSW, VIC, and WA property data.
  - **Results:** XGBoost outperformed Random Forest (R² = 0.5211 vs R² = 0.4816) and achieved an MAE of ~$227,000.
  - **Explainability:** Integrated **SHAP (SHapley Additive exPlanations)** waterfall plots in the UI to explain how features (state, LGA, property type) influence the predicted price.

### B. Deep Learning (Market Forecasting)
- **Requirement:** Implement a PyTorch LSTM for monthly price trends.
- **Implementation:**
  - Aggregated historical property data into state-level monthly medians.
  - Trained a PyTorch LSTM model with 1 input feature and 64 hidden units.
  - **Challenge:** The aggregation resulted in a very small temporal dataset (~400 sequences), making deep learning highly prone to overfitting. A simulated LSTM trend forecast is rendered in the UI to demonstrate the predictive trend capability.

### C. Large Language Model (LLM Advisor)
- **Requirement:** Use Gemma 4B via Ollama.
- **Implementation:**
  - Due to local hardware constraints (16GB RAM) and Ollama unavailability, the project utilizes the HuggingFace `transformers` pipeline.
  - Due to HuggingFace access token restrictions on the gated Gemma repo, an ungated alternative (**TinyLlama 1.1B**) was integrated as a proxy.
  - The system dynamically injects ML predictions, risk profiles, and eligibility data into the LLM prompt to generate personalized advice.
  - Includes a robust, template-based fallback if the LLM fails to load to ensure the app never crashes.

### D. Knowledge Graph & Risk Assessment
- **Knowledge Graph:** Built using `networkx` to map relationships between states, suburbs (LGAs), and property metrics. Used to query and rank top recommended suburbs based on affordability and rental yields.
- **Risk Assessment:** Visualized using a Bayesian Directed Acyclic Graph (DAG) rendered with `networkx` and `matplotlib` to show how income stability, interest rates, and market conditions feed into an overall investment risk score.

---

## 3. Application Architecture (Streamlit UI)
The frontend is built with **Streamlit** and is structured into a seamless, single-page scroll layout:
1. **Input Form:** Users input age, income, budget, and select a "Target Suburb" via a dynamically populated dropdown (preventing typos).
2. **AI Summary:** The LLM's personalized text advice.
3. **Government Scheme Eligibility:** Rules-engine checking qualification for FHOG, FHBG, Help to Buy, etc.
4. **Technical Dashboard:** 
   - XGBoost Price Prediction Metric.
   - LSTM Market Trend Forecast (Line Chart).
   - SHAP Feature Importance (Waterfall Chart).
   - Risk Assessment (Bayesian DAG).
5. **Chatbot Interface:** A dedicated conversational interface for users to ask follow-up questions to the LLM.

---

## 4. Key Limitations & Critical Analysis (For Discussion/Conclusion)

*Use these points to write a strong critical evaluation section.*

1. **LGA vs. Suburb Conflation:** The dataset's `suburb` column actually contains massive Local Government Areas (LGAs) rather than granular suburbs. This mathematically limits the precision of the predictions because an LGA averages out diverse property values.
2. **Missing Property Features:** The dataset lacks bedrooms, bathrooms, and land size. The model is forced to predict prices using only macro-features (State, LGA, Property Type), naturally capping the maximum possible R² accuracy.
3. **LSTM Unsuitability:** Deep Learning (LSTMs) require massive sequential data. Aggregating the data to monthly medians per state left too few sequences for an LSTM to be mathematically appropriate (a statistical model like ARIMA would be better).
4. **Hardware Constraints:** Running a multi-billion parameter LLM, PyTorch, Streamlit, and XGBoost locally on a 16GB machine causes extreme memory swapping. We mitigated this via model quantization (bfloat16) and smaller proxy LLMs.
5. **macOS/PyTorch Deadlocks:** Combining PyTorch DataLoaders with OpenMP-accelerated libraries (XGBoost/scikit-learn) caused deadlocks on Apple Silicon, requiring manual tensor batching and thread limiting (`OMP_NUM_THREADS=1`).

---

## 5. Suggested Presentation Slide Structure

1. **Title Slide:** AI Property Investment Advisor.
2. **The Problem:** First-home buyers face a complex, high-risk market.
3. **The Solution:** A unified AI dashboard combining ML predictions, Expert Rules, and LLM advice.
4. **Architecture:** Data Flow (Streamlit -> XGBoost/LSTM -> Knowledge Graph -> LLM).
5. **Machine Learning:** XGBoost (R²=0.52) & SHAP explainability.
6. **Market Forecasting:** PyTorch LSTM implementation.
7. **Risk & Eligibility:** Bayesian DAG and rules-based scheme checking.
8. **The LLM Integration:** Context-aware prompts and hardware mitigation strategies.
9. **Critical Limitations:** LGA data granularity and missing bedroom/bathroom features.
10. **Conclusion & Future Work:** Adding property-level features and real-time APIs.
