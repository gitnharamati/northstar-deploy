FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV HOST=0.0.0.0 PORT=7860 AGENT_LLM=auto PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "dashboard/app.py"]
