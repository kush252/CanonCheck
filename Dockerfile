FROM pathwaycom/pathway:latest

WORKDIR /app

COPY . /app

CMD ["python", "pathway_ingest.py"]
