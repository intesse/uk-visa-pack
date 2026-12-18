FROM python:3.12-slim

WORKDIR /app

COPY index.html README.md server.py ./
COPY rag ./rag

ENV HOST=0.0.0.0
ENV PORT=8080
ENV PYTHONUNBUFFERED=1

EXPOSE 8080

CMD ["python3", "-u", "server.py"]
