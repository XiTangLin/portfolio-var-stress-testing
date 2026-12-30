FROM python:3.12-slim

ARG GIT_SHA=dev
ENV GIT_SHA=${GIT_SHA} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY src/ ./src/
COPY reports/backtest_summary.csv ./reports/backtest_summary.csv
COPY scripts/make_sample_data.py ./scripts/make_sample_data.py

# Generate synthetic prices inside the image (avoids redistributing yfinance data)
RUN python scripts/make_sample_data.py

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]