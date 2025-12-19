# Restaurant Review Sentiment Analysis

Predicts restaurant review ratings (1-5 stars) using multiple ML approaches with a FastAPI web interface.

## Quick Start

```bash
# Clone repository
git clone <repository-url>
cd Sentiment-Analysis

# Setup environment
conda env create -f environment.yml
conda activate hf-nlp

# Run all notebooks and start API
make all

# Or start API only
uvicorn scripts.fastapi_sentiment:app --reload --port 8000
```

Visit http://localhost:8000

## Project Structure

```
├── notebooks/          # EDA, preprocessing, modeling (VADER, BOW, TF-IDF, transformers)
├── src/               # Utilities (evaluation, visualization, preprocessing)
├── scripts/           # FastAPI app with web UI
├── models/            # Saved models
└── data/              # Raw and preprocessed data
```

## API Usage

**Single prediction:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Great food!", "model_name": "DistilBERT Fine-tuned"}'
```

**Batch predictions:**
```bash
curl -X POST "http://localhost:8000/batch-predict" \
  -F "file=@reviews.csv" \
  -F "model_name=DistilBERT Fine-tuned" \
  -o predictions.csv
```

## Results & Key Insights

**Dataset**: ~10K restaurant reviews (2016-2019) with strong positive bias (63% rated 4-5 stars, 24% negative, 12% neutral)

## Models & Performance

| Model | Test Accuracy | Test R² |
|-------|--------------|---------|
| **DistilBERT Fine-tuned** | **66.5%** | **71.1%** |
| VADER (Unprocessed) | 44.3% | 33.9% |
| TF-IDF + Ridge | 31.1% | 68.3% |
| CountVectorizer + Ridge | 19.3% | 52.1% |

**Model Comparison**:
- Fine-tuned DistilBERT achieved 65% accuracy, outperforming bag-of-words models by 35 percentage points
- VADER (rule-based) performed surprisingly well at 44% accuracy with no training required
- Ridge regression outperformed Lasso and ElasticNet across all feature extraction methods

**Text Preprocessing Impact**:
- Aggressive preprocessing (stopwords, lemmatization, lowercasing) provided minimal benefit (~0.76% improvement) for traditional models
- Context-aware models (transformers) performed better with raw text, leveraging punctuation ("!!!"), capitalization ("TERRIBLE"), and word order
- This validates the dual-dataset strategy: heavily preprocessed for bag-of-words, raw text for transformers

**Vocabulary Analysis**:
- Preprocessing reduced vocabulary from ~15K to ~10K unique tokens through lemmatization
- Word frequency analysis revealed that "good" appeared frequently even in negative reviews (sarcasm, negation)
- Feature importance showed clear sentiment signals: "excellent", "amazing" (positive) vs "terrible", "worst" (negative)

## Key Features

- **4 modeling approaches**: VADER, CountVectorizer, TF-IDF, DistilBERT
- **Text preprocessing pipeline**: stopwords, lemmatization, cleaning
- **Web interface**: single/batch predictions with confidence scores
- **Automated workflow**: Makefile for reproducible execution
- **Model comparison**: preprocessed vs raw text analysis

## Tech Stack

Python • FastAPI • scikit-learn • Transformers • NLTK • Docker

## Contact

- GitHub: [@MengenL-ds](https://github.com/MengenL-ds)
- LinkedIn: [Mengen Liu](www.linkedin.com/in/mengen-liu-2343ab382)
