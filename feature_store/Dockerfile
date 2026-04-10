FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY feature_repo/ /app/feature_repo/
COPY setup_feast.py /app/

CMD ["python", "setup_feast.py"]
