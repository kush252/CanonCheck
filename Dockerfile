FROM pathwaycom/pathway:latest

WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . /app

CMD ["python", "pathway_ingest.py"]
