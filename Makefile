.PHONY: all clean eda preprocessing count_vectorizer tfidf vader transformer api run

# Conda environment
CONDA_ENV = hf-nlp
CONDA_RUN = conda run -n $(CONDA_ENV)

# Run all notebooks in order then start API
all: eda preprocessing count_vectorizer tfidf vader transformer api

# Run notebooks only
run: eda preprocessing count_vectorizer tfidf vader transformer

eda:
	$(CONDA_RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/EDA.ipynb

preprocessing:
	$(CONDA_RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/preprocessing.ipynb

count_vectorizer:
	$(CONDA_RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/count_vectorizer.ipynb

tfidf:
	$(CONDA_RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/TF-IDF.ipynb

vader:
	$(CONDA_RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/VADER.ipynb

transformer:
	$(CONDA_RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/transformer.ipynb

api:
	@echo "Starting FastAPI server..."
	$(CONDA_RUN) uvicorn scripts.fastapi_sentiment:app --host 0.0.0.0 --port 8000

clean:
	rm -f notebooks/*.nbconvert.ipynb