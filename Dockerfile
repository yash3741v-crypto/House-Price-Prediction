FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USD_TO_INR_RATE=85.0

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY house_prices.csv main.py app.py api.py ./
COPY src ./src
COPY models ./models
COPY reports ./reports
COPY graphs ./graphs

EXPOSE 8000 8501

# Default: run FastAPI server (override with `streamlit run app.py` for dashboard)
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
