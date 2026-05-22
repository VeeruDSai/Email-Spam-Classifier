import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Add parent directory to path so we can import modules
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.preprocessing.preprocess import clean_text
from src.features.vectorize import get_vectorizer

def train_model():
    # Paths
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    data_path = os.path.join(base_dir, 'data', 'cleaned', 'spam_clean.csv')
    output_dir = os.path.join(base_dir, 'outputs')
    
    # Ensure outputs directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    print("Preprocessing text...")
    df['clean_text'] = df['text'].apply(clean_text)
    
    # Split data
    X = df['clean_text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Building pipeline...")
    pipeline = Pipeline([
        ('vectorizer', get_vectorizer()),
        ('classifier', LogisticRegression(max_iter=1000))
    ])
    
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    predictions = pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    
    # Save the pipeline
    model_path = os.path.join(output_dir, 'spam_classifier_pipeline.pkl')
    print(f"Saving model to {model_path}...")
    joblib.dump(pipeline, model_path)
    print("Training complete!")

if __name__ == "__main__":
    train_model()
