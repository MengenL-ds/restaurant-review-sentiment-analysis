# Restaurant Review Sentiment Analysis - Docker Image
FROM continuumio/miniconda3:latest

WORKDIR /app

# Copy environment file and create conda environment
COPY environment.yml .
RUN conda env create -f environment.yml && conda clean -afy

# Copy all necessary files
COPY scripts/ scripts/
COPY models/ models/
COPY results/ results/
COPY src/ src/

# Expose port
EXPOSE 8000

# Activate conda environment and run the application
SHELL ["conda", "run", "-n", "sentiment-analysis", "/bin/bash", "-c"]
CMD ["conda", "run", "-n", "sentiment-analysis", "uvicorn", "scripts.fastapi_sentiment:app", "--host", "0.0.0.0", "--port", "8000"]
