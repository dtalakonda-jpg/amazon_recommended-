# 🛍️ Amazon Product Recommendation Engine

A powerful, AI-driven product discovery tool that uses Natural Language Processing (NLP) to find the perfect Amazon products based on your specific, detailed requirements.

![App Screenshot](https://raw.githubusercontent.com/streamlit/multi-page-app-example/main/images/banner.png) *(Note: Replace with actual screenshot if available)*

## 🚀 Overview

Typical search engines focus on keyword matching. The **Amazon Product Recommendation Engine** goes further by analyzing the semantic meaning of your needs. Whether you're looking for "noise-cancelling headphones with deep bass and long battery life" or "a lightweight laptop for video editing under $1000", our engine ranks results based on how well they actually match your *description*, not just the search term.

## ✨ Key Features

- **Semantic Search:** Uses TF-IDF vectorization and Cosine Similarity to rank products.
- **Real-Time Data:** Integrates with the [Real-Time Amazon Data API](https://rapidapi.com/letscrape-6bRBa3QG1q/api/real-time-amazon-data) via RapidAPI.
- **Smart Filtering:** Analyzes product titles and descriptions to find the best match.
- **Match Scoring:** Provides a percentage-based match score for every recommendation.
- **Mock Data Mode:** Test the ML features instantly without needing an API key.
- **Direct Purchase:** Quick links to view and buy products directly on Amazon.

## 🛠️ Tech Stack

- **Frontend:** [Streamlit](https://streamlit.io/)
- **Machine Learning:** [Scikit-learn](https://scikit-learn.org/) (TF-IDF, Cosine Similarity)
- **Data Processing:** [Pandas](https://pandas.pydata.org/)
- **API Integration:** Python `requests`

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd amazon-recommender
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

## 🔑 Configuration

To fetch live data, you'll need a RapidAPI key:
1. Sign up at [RapidAPI](https://rapidapi.com/).
2. Subscribe to the [Real-Time Amazon Data API](https://rapidapi.com/letscrape-6bRBa3QG1q/api/real-time-amazon-data) (there is a free tier).
3. Enter your API key in the app's sidebar.

## 🧠 How it Works

1. **Phase 1: Broad Retrieval**: The app fetches the top results from Amazon for a general category (e.g., "Laptops").
2. **Phase 2: NLP Analysis**: 
   - The user's detailed requirement is cleaned and tokenized.
   - We use **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert text into mathematical vectors.
   - **Cosine Similarity** calculates the "distance" between your requirement and each product.
3. **Phase 3: Deep Match**: High-scoring products are presented with a detailed breakdown of matched keywords and similarity metrics.

---
Built with ❤️ by [Your Name/Organization]
