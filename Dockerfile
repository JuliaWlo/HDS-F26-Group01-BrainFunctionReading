FROM python:3.12.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY run_project.py .
COPY data/processed/manifest.csv ./data/processed/manifest.csv
COPY data/processed/eeg_features.csv ./data/processed/eeg_features.csv

ENTRYPOINT ["python", "run_project.py"]
CMD ["--from-features", "--output-dir", "results"]