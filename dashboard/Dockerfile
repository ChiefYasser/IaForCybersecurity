FROM python:3.12-slim
RUN pip install --no-cache-dir streamlit==1.40.2 pandas==2.2.3
WORKDIR /app
COPY app.py .
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
