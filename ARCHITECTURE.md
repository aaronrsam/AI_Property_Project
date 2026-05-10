# AI Property Investment Advisor Architecture

This document outlines the architecture of the AI Property Investment Advisor, an application designed to assist Australian first-home buyers by providing personalised property advice, market trend forecasting, and scheme eligibility checks.

## System Overview

The system is built as a modular monolithic application, exposed via a Streamlit web interface. It combines traditional rule-based expert systems with modern machine learning and large language models (LLMs).

### Core Components

1. **Frontend Interface (`main.py`)**
   - Built with **Streamlit** to provide an interactive, stateful web application.
   - Manages user input collection via structured forms (age, income, budget, etc.).
   - Orchestrates calls to backend modules and renders analytical results (SHAP plots, Bayesian DAGs, LSTM forecasts) into cohesive dashboards.

2. **Machine Learning Predictors (`price_predictor.py`)**
   - **Tabular Models (Random Forest / XGBoost)**: Trained on historical property features (state, suburb, property type) to predict the price of specific properties. Includes SHAP integration for feature importance explainability.
   - **Time-Series Forecasting (PyTorch LSTM)**: Predicts forward-looking state-level monthly price trends based on historical median prices. This satisfies the requirement for temporal forecasting and provides macro-level market insight.

3. **Knowledge Graph & Schemas (`knowledge_graph.py`, `schemas.py`)**
   - **Data Structures**: Uses Python `dataclasses` (e.g., `UserProfile`, `EligibilityResult`) to maintain strict typing across module boundaries.
   - **Knowledge Graph**: Implemented using `networkx`, it maps relationships between states, suburbs, property metrics, and external factors. Provides semantic querying, such as ranking suburbs based on affordability and rental yields.

4. **LLM Advisor (`llm_advisor.py`)**
   - Utilizes HuggingFace `transformers` to load a locally-run LLM (e.g., TinyLlama as a stand-in for Gemma).
   - Generates personalized investment summaries and powers a conversational chat interface by taking the outputs of the ML models and rules engines as context.
   - Includes a robust template-based fallback system if the LLM fails to initialize or the user lacks sufficient memory.

5. **Expert & Risk Systems (Inline/Fallbacks)**
   - **Eligibility Checks**: Evaluates the user profile against a matrix of Australian government schemes (e.g., FHOG, FHBG).
   - **Risk Assessment**: Calculates a holistic risk score based on affordability stress (repayment to income ratio) and deposit percentages, visualised via a Bayesian Directed Acyclic Graph (DAG).

## Data Flow

1. **Input**: User submits details via the Streamlit UI.
2. **Analysis**:
   - `price_predictor` calculates the estimated price of their target property and fetches the state-level market forecast.
   - The eligibility engine evaluates which grants apply.
   - The risk engine determines the overall risk rating.
   - `knowledge_graph` queries the top recommended suburbs.
3. **Synthesis**: The results are aggregated into a context dictionary and passed to the `llm_advisor`.
4. **Presentation**: The Streamlit UI renders the final predictive metrics, interactive plots (SHAP, LSTM trend, Bayesian DAG), and the LLM's natural language advice.

## Dependencies

- **Data Processing**: `pandas`, `numpy`, `scikit-learn`
- **Machine Learning**: `xgboost`, `torch`
- **Explainability & Graphs**: `shap`, `networkx`
- **LLM**: `transformers`, `accelerate`
- **UI & Visualisation**: `streamlit`, `matplotlib`
