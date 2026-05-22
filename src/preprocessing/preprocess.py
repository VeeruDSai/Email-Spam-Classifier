import re
import string

def clean_text(text):
    """
    Cleans the input text by:
    - Lowercasing
    - Removing special characters and punctuation
    - Removing extra whitespace
    """
    if not isinstance(text, str):
        return ""
        
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text