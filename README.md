
***

# AI Property Investment Advisor

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-orange.svg)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C.svg)
![LLM](https://img.shields.io/badge/AI-HuggingFace%20Transformers-yellow.svg)

An intelligent, data-driven web application designed to help Australian first-home buyers navigate the complex property market. This system acts as a holistic financial co-pilot by combining Machine Learning price predictions, Deep Learning market forecasting, deterministic Expert Rules for government grants, and a Large Language Model (LLM) to synthesize complex data into personalized, human-readable advice.

## Key Features

- **Accurate Price Prediction:** Uses an XGBoost model trained on 3.4 million property transactions across NSW, VIC, and WA to predict property prices.
- **Market Trend Forecasting:** Utilizes a PyTorch LSTM to forecast state-level monthly price trends.
- **Government Scheme Eligibility:** A deterministic rules engine evaluates user profiles against official Australian grants (FHBG, FHOG, Help to Buy, Stamp Duty Concessions).
- **Financial Risk Assessment:** Visualizes financial risk (affordability stress, interest rate impacts) using Bayesian Directed Acyclic Graphs (DAGs).
- **Explainable AI (XAI):** Integrates SHAP (SHapley Additive exPlanations) waterfall plots to provide absolute transparency on how geographic and property features influence the final price prediction.
- **LLM-Powered Advisory & Chat:** Ingests raw analytical metrics and uses a local LLM to generate a personalized investment summary and power a conversational chatbot for follow-up questions.

## System Architecture

The application is built as a modular monolith exposed via a Streamlit frontend. 

1. **Input & Profile:** User submits age, income, and budget data.
2. **Machine Learning Layer:** XGBoost predicts the target property price; PyTorch LSTM fetches macro-market trends.
3. **Expert System Layer:** Evaluates grant eligibility and calculates risk scores based on RBA and AIHW benchmarks.
4. **Knowledge Graph Layer:** Built with `networkx` to rank and recommend suburbs based on affordability and ABS SEIFA demographic indexes.
5. **Synthesis (LLM):** All data points are injected as context into an LLM (TinyLlama/Gemma via HuggingFace), which generates the final advisory report.

## Tech Stack

- **Frontend & UI:** Streamlit
- **Data Engineering:** Pandas, NumPy
- **Machine Learning:** XGBoost, Scikit-Learn (Random Forest baseline)
- **Deep Learning:** PyTorch (LSTM)
- **Generative AI:** HuggingFace `transformers` (Local LLM inference)
- **Explainability & Graphs:** SHAP, NetworkX, Matplotlib

## The Data Pipeline

The models are powered by a robust data pipeline merging multiple authoritative sources:
- **Core Property Data:** NSW Valuer General, Melbourne Housing Dataset (Kaggle), QLD Open Data (~3.4M rows).
- **Macro-Economic Data:** RBA Interest Rate Tables, ABS CPI (Inflation), AIHW Housing Affordability benchmarks.
- **Demographics:** ABS Census + SEIFA indexes.

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/AI_Property_Project.git
   cd AI_Property_Project
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   streamlit run main.py
   ```
   *Note: Ensure your machine has sufficient RAM (16GB+ recommended) as running XGBoost models and local LLMs simultaneously is memory-intensive.*

## Known Limitations & Critical Findings

As part of our rigorous architectural review, the following limitations were identified:
- **LGA vs. Suburb Conflation:** The dataset aggregates locations by Local Government Areas (LGAs) rather than granular suburbs, smoothing out hyper-local price variations.
- **Missing Micro-Features:** The predictive models lack granular property features (e.g., bedrooms, bathrooms, land size). Integrating this data in the future would instantly double the predictive R² accuracy.
- **LSTM Sequence Constraints:** Aggregating 3.4M property sales into state-level monthly medians resulted in a small temporal dataset (~400 sequences). While the PyTorch LSTM fulfills the architectural requirement, a statistical model like ARIMA would be more mathematically appropriate for this data shape.
- **Hardware Bottlenecks:** Due to severe memory swapping when combining Streamlit, XGBoost, and large LLMs (like Gemma 4B) on local machines, the application utilizes quantized models and robust template-based fallbacks to ensure stability.


---
*Developed as part of the AI subject project at the University of Technology Sydney (UTS).*
