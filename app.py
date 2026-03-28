import streamlit as st
import requests
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

st.set_page_config(page_title="Amazon ML Recommender", layout="wide")

st.title("🛍️ Amazon Product Recommendation Engine")
st.write("Using NLP & ML to find the best match for your specific requirements.")

# Sidebar for API config
st.sidebar.header("API Configuration")
rapidapi_key = st.sidebar.text_input("Enter your RapidAPI Key", type="password", value="b1a4a4a397msh0bca675de47d87fp17a28djsn69a6a8ed2814")
st.sidebar.markdown("[Get your API Key from RapidAPI](https://rapidapi.com/letscrape-6bRBa3QG1q/api/real-time-amazon-data)")

st.sidebar.divider()
st.sidebar.header("Testing Mode")
use_mock_data = st.sidebar.checkbox("Use Mock Data (No API Key Required)", value=False, help="Check this to test the Machine Learning NLP features without making real API calls.")

def clean_text(text):
    """Clean and preprocess text for NLP."""
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

@st.cache_data(show_spinner=False)
def fetch_amazon_data(query, api_key, use_mock=False):
    """Fetch live data from RapidAPI's Real-Time Amazon Data or use mock data."""
    if use_mock or not api_key.strip():
        # Return mock data for testing ML functionality
        return [
            {
                "product_title": "Sony WH-1000XM5 Wireless Noise Canceling Headphones",
                "product_price": "$398.00",
                "product_star_rating": "4.6",
                "product_num_ratings": 12500,
                "product_photo": "https://m.media-amazon.com/images/I/41DswOJBsrL._AC_SX679_.jpg",
                "product_url": "#"
            },
            {
                "product_title": "Bose QuietComfort Earbuds II, Wireless, Noise Cancelling",
                "product_price": "$279.00",
                "product_star_rating": "4.4",
                "product_num_ratings": 8900,
                "product_photo": "https://m.media-amazon.com/images/I/51A1b2FmvkL._AC_SX679_.jpg",
                "product_url": "#"
            },
            {
                "product_title": "Apple AirPods Max Wireless Over-Ear Headphones, Active Noise Cancelling",
                "product_price": "$479.00",
                "product_star_rating": "4.6",
                "product_num_ratings": 15000,
                "product_photo": "https://m.media-amazon.com/images/I/81PjIe-C7tL._AC_SX679_.jpg",
                "product_url": "#"
            },
            {
                "product_title": "JBL Tune 510BT: Wireless On-Ear Headphones with Purebass Sound",
                "product_price": "$39.95",
                "product_star_rating": "4.5",
                "product_num_ratings": 35000,
                "product_photo": "https://m.media-amazon.com/images/I/61kFL7ywsZS._AC_SX679_.jpg",
                "product_url": "#"
            },
            {
                "product_title": "Sennheiser Momentum 4 Wireless Headphones - Auto On/Off",
                "product_price": "$295.00",
                "product_star_rating": "4.5",
                "product_num_ratings": 4200,
                "product_photo": "https://m.media-amazon.com/images/I/51ow-Gtbq5L._AC_SX679_.jpg",
                "product_url": "#"
            }
        ]

    url = "https://real-time-amazon-data.p.rapidapi.com/search"
    querystring = {
        "query": query, 
        "page": "1", 
        "country": "US", 
        "sort_by": "RELEVANCE", 
        "product_condition": "ALL"
    }
    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": "real-time-amazon-data.p.rapidapi.com"
    }
    try:
        response = requests.get(url, headers=headers, params=querystring)
        response.raise_for_status()
        data = response.json()
        return data.get('data', {}).get('products', [])
    except requests.exceptions.HTTPError as err:
        if response.status_code == 403:
            st.error("❌ **403 Forbidden Error:** Your API Key is valid, but you are not *subscribed* to this specific API. Please click the 'Subscribe to Test' button on the RapidAPI page for 'Real-Time Amazon Data'. Falling back to mock data...")
        else:
            st.error(f"Error fetching data: {err}")
        # Fallback to mock data on error so the app doesn't break
        return fetch_amazon_data(query, "", use_mock=True)
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return fetch_amazon_data(query, "", use_mock=True)

def get_recommendations(user_desc, products):
    """
    Use NLP (TF-IDF & Cosine Similarity) to match the user's detailed description 
    with the product titles and features.
    """
    if not products:
        return []

    df = pd.DataFrame(products)

    # Ensure necessary column exists
    if 'product_title' not in df.columns:
        return []

    # Map content for NLP (we can combine title and other fields if available)
    df['content'] = df['product_title']
    df['clean_content'] = df['content'].apply(clean_text)

    # Clean the user's detailed requirement
    clean_user_desc = clean_text(user_desc)
    
    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english')

    # Fit and transform all text (products + user description)
    all_text = df['clean_content'].tolist() + [clean_user_desc]
    try:
        tfidf_matrix = vectorizer.fit_transform(all_text)
    except ValueError:
        # Handle cases where vocabulary is empty after stopword removal
        df['similarity_score'] = 0.0
        return df.to_dict('records')

    # Compute cosine similarity between the user vector (last item) and all product vectors
    user_vector = tfidf_matrix[-1]
    item_vectors = tfidf_matrix[:-1]
    similarities = cosine_similarity(user_vector, item_vectors).flatten()

    # Assign similarity scores to original dataframe and sort
    df['similarity_score'] = similarities
    df = df.sort_values(by='similarity_score', ascending=False)

    return df.to_dict('records')

# Main UI layout
st.markdown("### Step 1: Broad Search")
search_query = st.text_input("Search Category (e.g., Laptops, Headphones):", "Headphones")

st.markdown("### Step 2: NLP Filtering Preference")
detailed_req = st.text_area(
    "Detailed Requirements (ML will score matches based on this):", 
    "I need noise cancelling wireless headphones over-ear with deep bass and long battery life"
)

if st.button("🔍 Get ML Recommendations", type="primary"):
    if not use_mock_data and not rapidapi_key.strip():
        st.warning("⚠️ Please enter your RapidAPI key in the sidebar, or check 'Use Mock Data' to test the app.")
    else:
        # Phase 1: Fetch
        with st.spinner(f"Fetching data for '{search_query}'..."):
            raw_products = fetch_amazon_data(search_query, rapidapi_key, use_mock=use_mock_data)

        # Phase 2: Analyze
        if raw_products:
            with st.spinner("Applying NLP to rank matching products..."):
                recommended = get_recommendations(detailed_req, raw_products)

            st.success(f"Successfully analyzed {len(raw_products)} products!")
            
            st.divider()
            st.subheader("🏆 Top Recommended Products")
            
            # Display the top 5 matches
            for i, item in enumerate(recommended[:5]): 
                with st.container():
                    col1, col2 = st.columns([1, 4])
                    
                    with col1:
                        # Real-Time Amazon Data API might use various keys for the image
                        image_url = item.get('product_photo') or item.get('product_main_image_url') or item.get('product_image') or item.get('image')
                        
                        if image_url:
                            st.image(image_url, use_container_width=True)
                        else:
                            st.info("No image available")
                            
                    with col2:
                        product_url = item.get('product_url', '#')
                        st.markdown(f"#### {i+1}. [{item.get('product_title')}]({product_url})")
                        
                        price = item.get('product_price', 'N/A')
                        rating = item.get('product_star_rating', 'N/A')
                        reviews = item.get('product_num_ratings', 0)
                        
                        st.markdown(f"**Price:** {price} | **Rating:** {rating}⭐ ({reviews} reviews)")

                        # Provide a visual representation of the ML match score
                        score = item['similarity_score']
                        normalized_score = min(score, 1.0) # Ensure it doesn't exceed 1.0 for progress bar
                        
                        st.write(f"**NLP Match Score:** {score * 100:.1f}%")
                        st.progress(normalized_score)
                        # Add an expander for detailed NLP metrics
                        with st.expander("📊 View NLP Analytics & Match Details"):
                            st.markdown(f"- **Cosine Similarity Score:** `{score:.4f}`")
                            
                            # Calculate simple keyword overlap for explainability
                            user_words = set(clean_text(detailed_req).split())
                            prod_words = set(clean_text(item.get('product_title', '')).split())
                            overlap = user_words.intersection(prod_words)
                            
                            # Filter out very short words from overlap
                            meaningful_overlap = [w for w in overlap if len(w) > 2]
                            
                            if meaningful_overlap:
                                st.markdown("- **Matched Keywords:** " + ", ".join([f"`{w}`" for w in meaningful_overlap]))
                            else:
                                st.markdown("- **Matched Keywords:** *Contextual/Semantic match only*")
                                
                            st.markdown("- **Algorithm:** TF-IDF (Term Frequency-Inverse Document Frequency) + Vector Space Model")

                        # Add a button to view/buy on Amazon
                        if product_url and product_url != '#':
                            st.markdown(f'<a href="{product_url}" target="_blank" style="display: inline-block; padding: 0.5em 1em; color: white; background-color: #FF9900; background-image: linear-gradient(to bottom, #f7dfa5, #f0c14b); border: 1px solid #a88734; border-radius: 3px; text-decoration: none; font-weight: bold; margin-top: 10px; color: #111;">🛒 Buy on Amazon</a>', unsafe_allow_html=True)
                        else:
                            st.info("Product link not available")

                    st.divider()
        else:
            st.error("No products retrieved. This could be due to an invalid API key, an exhausted quota, or no items matching the broad category.")
