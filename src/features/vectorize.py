from sklearn.feature_extraction.text import TfidfVectorizer

def get_vectorizer():
    """
    Returns a configured TF-IDF Vectorizer.
    """
    return TfidfVectorizer(
        max_features=5000, 
        stop_words='english',
        ngram_range=(1, 2)
    )
