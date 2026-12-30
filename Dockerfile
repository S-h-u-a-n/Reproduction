FROM python:3.14.10
RUN pip install --no-cache-dir "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir pytest==9.0.1 numpy
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
