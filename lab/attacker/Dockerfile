FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends nmap curl \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir requests
WORKDIR /scenarios
CMD ["sleep", "infinity"]
