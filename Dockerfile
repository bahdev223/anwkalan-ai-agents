FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir . && useradd --uid 10001 --create-home service
USER service
EXPOSE 8000
CMD ["uvicorn", "anwkalan_ai_agents.api:app", "--host", "0.0.0.0", "--port", "8000"]
