import os
import subprocess
import sys
import time

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'outputs', 'spam_classifier_pipeline.pkl')
    
    # Train the model if it doesn't exist
    if not os.path.exists(model_path):
        print("Model not found. Running training script...")
        train_script = os.path.join(base_dir, 'src', 'models', 'train.py')
        subprocess.run([sys.executable, train_script], check=True)
        print("Training completed.")
    
    # Start the backend server
    print("\nStarting the backend API server...")
    app_script = os.path.join(base_dir, 'src', 'backend', 'app.py')
    
    try:
        subprocess.run([sys.executable, app_script])
    except KeyboardInterrupt:
        print("\nShutting down server...")

if __name__ == "__main__":
    main()