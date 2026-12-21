FROM python:3.12.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY run_project.py .
# derived tables (no raw signals): manifest + EEG, eye-gaze features. eye_features.csv is required for fusion, correlations and models
COPY data/processed/manifest.csv data/processed/eeg_features.csv data/processed/eye_features.csv ./data/processed/

ENTRYPOINT ["python", "run_project.py"]
CMD ["--from-features", "--output-dir", "results"]