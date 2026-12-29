FROM python:3.12-slim

RUN pip install --no-cache-dir "numpy>=1.24"

WORKDIR /action
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps .

ENTRYPOINT ["python", "-m", "quant_regress.action"]
