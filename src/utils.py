import pickle
import numpy as np
import pandas as pd
import os

from sklearn.feature_extraction.text import CountVectorizer

def get_word_freq(text_series, n=20):
    """Extract top N most common words using CountVectorizer"""
    vectorizer = CountVectorizer(
        max_features=n,
        stop_words='english',  # Built-in English stop words
        min_df=2,              # Word must appear in at least 2 documents
        token_pattern=r'\b[a-z]{3,}\b'  # Only lowercase words with 3+ chars
    )
    
    # Fit and get word counts
    X = vectorizer.fit_transform(text_series.dropna().astype(str))
    word_counts = X.sum(axis=0).A1
    words = vectorizer.get_feature_names_out()
    
    # Return sorted by frequency
    return sorted(zip(words, word_counts), key=lambda x: x[1], reverse=True)

def save_model(results, best_model, cv_pre, best_model_name, save_as):
    # Save the best model and vectorizer
    model_data = {
        'model': best_model,
        'vectorizer': cv_pre,
        'model_name': best_model_name,
        'model_params': results[best_model_name]['best_params'],
        'test_accuracy': results[best_model_name]['test_acc'],
        'test_r2': results[best_model_name]['test_r2'],
        'test_rmse': results[best_model_name]['test_rmse']
    }

    # Save to pickle file
    with open(f'../models/{save_as}.pkl', 'wb') as f:
        pickle.dump(model_data, f)

    # Save results to CSV
    results_path = '../results/model_results.csv'
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    # Load existing results or create new dataframe
    if os.path.exists(results_path):
        existing_df = pd.read_csv(results_path)
        # Remove old entry with same model name if exists
        existing_df = existing_df[existing_df['model_name'] != save_as]
    else:
        existing_df = pd.DataFrame(columns=['model_name', 'test_accuracy', 'test_r2'])
    
    # Add new results
    results_data = {
        'model_name': [save_as],
        'test_accuracy': [results[best_model_name]['test_acc']],
        'test_r2': [results[best_model_name]['test_r2']]
    }
    results_df = pd.DataFrame(results_data)
    results_df = pd.concat([existing_df, results_df], ignore_index=True)
    results_df.to_csv(results_path, index=False)

    print(f"Model: {save_as}")
    print(f"Test Accuracy: {results[best_model_name]['test_acc']:.2%}")
    print(f"Test R^2: {results[best_model_name]['test_r2']:.4f}")

def round_to_half_and_clip(y):
    y = np.round(y * 2) / 2
    return np.clip(y, 1, 5)

def save_results(model_name, test_accuracy, test_r2=None):
    """Save model results to CSV without training/saving model"""
    results_path = '../results/model_results.csv'
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    # Load existing results or create new dataframe
    if os.path.exists(results_path):
        existing_df = pd.read_csv(results_path)
        # Remove old entry with same model name if exists
        existing_df = existing_df[existing_df['model_name'] != model_name]
    else:
        existing_df = pd.DataFrame(columns=['model_name', 'test_accuracy', 'test_r2'])
    
    # Add new results
    results_data = {
        'model_name': [model_name],
        'test_accuracy': [test_accuracy],
        'test_r2': [test_r2 if test_r2 is not None else 'N/A']
    }
    results_df = pd.DataFrame(results_data)
    results_df = pd.concat([existing_df, results_df], ignore_index=True)
    results_df.to_csv(results_path, index=False)
    
    print(f"Results saved to {results_path}")

def save_model_results(model_name, accuracy, r2):
    """
    Save or update model evaluation results in a CSV file.

    Parameters
    ----------
    model_name : str
        Name of the model (e.g., 'VADER (Unprocessed)', 'DistilBERT Fine-tuned')
    accuracy : float
        Test accuracy
    r2 : float
        R² score
    results_file : str
        Path to results CSV
    """

    results_file = "../results/model_results.csv"

    # Load existing results if they exist
    if pd.io.common.file_exists(results_file):
        results_df = pd.read_csv(results_file)
        # Remove old entry for same model
        results_df = results_df[results_df["model_name"] != model_name]
    else:
        results_df = pd.DataFrame()

    # New row
    new_row = pd.DataFrame([{
        "model_name": model_name,
        "test_accuracy": accuracy,
        "test_r2": r2
    }])

    # Append and save
    results_df = pd.concat([results_df, new_row], ignore_index=True)
    results_df.to_csv(results_file, index=False)

    print(f"{model_name} | Accuracy: {accuracy:.4f} | R^2: {r2:.4f}")