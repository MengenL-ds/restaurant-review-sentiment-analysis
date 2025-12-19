# Restaurant Review Sentiment Analysis API
# Multi-model sentiment analyzer supporting DistilBERT, TF-IDF, CountVectorizer, and VADER

# Web framework imports
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import io

# ML/DL libraries
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import pandas as pd
import numpy as np
import pickle
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import os

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

# Initialize FastAPI app
app = FastAPI()
app.mount("/static", StaticFiles(directory=os.path.join(SCRIPT_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(SCRIPT_DIR, "templates"))

# Load model performance metrics from CSV
results_df = pd.read_csv(os.path.join(BASE_DIR, "results", "model_results.csv"))
available_models = results_df['model_name'].tolist()

# Select model with highest accuracy as default
best_model_name = results_df.loc[results_df['test_accuracy'].idxmax(), 'model_name']

# Dictionary to store all loaded models
loaded_models = {}

def load_all_models():
    """Load all available models into memory at startup"""
    models_dir = os.path.join(BASE_DIR, "models")
    
    # Load transformer model (DistilBERT)
    if "DistilBERT Fine-tuned" in available_models:
        model_path = os.path.join(models_dir, "transformer")
        loaded_models['DistilBERT Fine-tuned'] = {
            'model': AutoModelForSequenceClassification.from_pretrained(model_path).eval(),
            'tokenizer': AutoTokenizer.from_pretrained(model_path),
            'type': 'transformer'
        }
    
    # Load CountVectorizer + Ridge regression model
    if "CountVectorizer + Ridge" in available_models:
        with open(os.path.join(models_dir, "CountVectorizer + Ridge.pkl"), 'rb') as f:
            loaded_models['CountVectorizer + Ridge'] = pickle.load(f)
            loaded_models['CountVectorizer + Ridge']['type'] = 'sklearn'
    
    # Load TF-IDF + Ridge regression model
    if "IF-IDF + Ridge" in available_models:
        with open(os.path.join(models_dir, "IF-IDF + Ridge.pkl"), 'rb') as f:
            loaded_models['IF-IDF + Ridge'] = pickle.load(f)
            loaded_models['IF-IDF + Ridge']['type'] = 'sklearn'
    
    # Load VADER sentiment analyzer
    if "VADER (Unprocessed)" in available_models:
        loaded_models['VADER (Unprocessed)'] = {
            'model': SentimentIntensityAnalyzer(),
            'type': 'vader'
        }

load_all_models()

# Request schema for API
class ReviewRequest(BaseModel):
    text: str  # Review text to analyze
    model_name: str = None  # Optional model selection (defaults to best)

def predict_with_model(text, model_name):
    """Predict sentiment rating for given text using specified model
    Args:
        text: Restaurant review text
        model_name: Name of model to use for prediction
    Returns:
        dict: Contains predicted_rating, confidence, probabilities
    """
    if model_name not in loaded_models:
        raise HTTPException(status_code=400, detail=f"Model '{model_name}' not available")
    
    model_data = loaded_models[model_name]
    model_type = model_data.get('type')
    
    if model_type == 'transformer':
        # DistilBERT: Transformer-based neural network prediction
        tokenizer = model_data['tokenizer']
        model = model_data['model']
        
        # Tokenize and encode input text
        encoded_input = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        
        # Get model predictions without gradient computation
        with torch.no_grad():
            output = model(**encoded_input)
            scores = output.logits[0].detach().numpy()
            scores = softmax(scores)  # Convert logits to probabilities
            predicted_label = int(np.argmax(scores))  # Get highest probability class
            # Convert label (0-8) to rating (1.0-5.0)
            predicted_rating = (predicted_label / 2) + 1.0
            
            return {
                "model": model_name,
                "predicted_rating": predicted_rating,
                "confidence": float(scores[predicted_label]),
                "probabilities": {f"{i/2 + 1.0:.1f}": float(scores[i]) for i in range(9)}
            }
    
    elif model_type == 'sklearn':
        # Sklearn models: CountVectorizer or TF-IDF + Ridge Regression
        vectorizer = model_data['vectorizer']
        model = model_data['model']
        
        # Transform text to feature vector
        X = vectorizer.transform([text])
        # Get prediction from Ridge regression
        predicted_rating = float(model.predict(X)[0])
        predicted_rating = max(1.0, min(5.0, predicted_rating))  # Clamp to valid range
        
        # Round to nearest 0.5 (1.0, 1.5, 2.0, ...)
        predicted_rating = round(predicted_rating * 2) / 2
        
        # Generate probability distribution (distance-based approximation)
        probabilities = {}
        for i in range(9):
            rating = (i / 2) + 1.0
            distance = abs(rating - predicted_rating)
            # Probability decreases linearly with distance from prediction
            prob = max(0, 1 - (distance / 2))
            probabilities[f"{rating:.1f}"] = prob
        
        # Normalize so probabilities sum to 1
        total = sum(probabilities.values())
        probabilities = {k: v/total for k, v in probabilities.items()}
        
        return {
            "model": model_name,
            "predicted_rating": predicted_rating,
            "confidence": probabilities[f"{predicted_rating:.1f}"],
            "probabilities": probabilities
        }
    
    elif model_type == 'vader':
        # VADER: Lexicon-based sentiment analyzer
        analyzer = model_data['model']
        # Get compound sentiment score (-1=negative, 0=neutral, +1=positive)
        scores = analyzer.polarity_scores(text)
        compound = scores['compound']
        
        # Map compound score (-1 to 1) to star rating (1.0 to 5.0)
        predicted_rating = ((compound + 1) / 2) * 4 + 1
        predicted_rating = max(1.0, min(5.0, predicted_rating))  # Clamp
        predicted_rating = round(predicted_rating * 2) / 2  # Round to nearest 0.5
        
        # Generate probability distribution (distance-based approximation)
        probabilities = {}
        for i in range(9):
            rating = (i / 2) + 1.0
            distance = abs(rating - predicted_rating)
            prob = max(0, 1 - (distance / 2))
            probabilities[f"{rating:.1f}"] = prob
        
        # Normalize probabilities
        total = sum(probabilities.values())
        probabilities = {k: v/total for k, v in probabilities.items()}
        
        return {
            "model": model_name,
            "predicted_rating": predicted_rating,
            "confidence": probabilities[f"{predicted_rating:.1f}"],
            "probabilities": probabilities
        }
    
    # Handle unknown model types
    raise HTTPException(status_code=500, detail="Unknown model type")


# API Endpoints

@app.post("/predict")
def predict(request: ReviewRequest):
    """Predict sentiment rating for a review
    
    POST /predict with JSON body: {"text": "review text", "model_name": "optional"}
    Returns: {"model": str, "predicted_rating": float, "confidence": float, "probabilities": dict}
    """
    # Use specified model or default to best performing model
    model_name = request.model_name or best_model_name
    return predict_with_model(request.text, model_name)

@app.post("/batch-predict")
async def batch_predict(file: UploadFile = File(...), model_name: str = None):
    """Batch predict sentiment ratings from CSV file
    
    Expects CSV with 'review' column, returns CSV with predictions
    """
    # Use specified model or default
    model_name = model_name or best_model_name
    
    # Read uploaded CSV
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    
    # Validate CSV format
    if 'review' not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must contain 'review' column")
    
    # Make predictions for each review
    predictions = []
    for review_text in df['review']:
        try:
            result = predict_with_model(str(review_text), model_name)
            predictions.append({
                'predicted_rating': result['predicted_rating'],
                'confidence': result['confidence']
            })
        except Exception as e:
            predictions.append({'predicted_rating': None, 'confidence': None})
    
    # Add predictions to dataframe
    df['predicted_rating'] = [p['predicted_rating'] for p in predictions]
    df['confidence'] = [p['confidence'] for p in predictions]
    df['model'] = model_name
    
    # Convert to CSV and return as download
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"}
    )

@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    """Render main webpage with model selector"""
    # Build HTML options for model dropdown with accuracy/R² metrics
    model_options = ""
    for _, row in results_df.iterrows():
        selected = "selected" if row['model_name'] == best_model_name else ""
        acc, r2 = row['test_accuracy'] * 100, row['test_r2'] * 100
        model_options += f'<option value="{row["model_name"]}" {selected}>{row["model_name"]} ({acc:.1f}%, {r2:.1f}%)</option>\n'
    
    # Render HTML template with model options
    return templates.TemplateResponse("index.html", {"request": request, "model_options": model_options})


