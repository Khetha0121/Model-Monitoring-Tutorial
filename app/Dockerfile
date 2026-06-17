FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the model and generate the reference dataset at build time so the
# image is self-contained. In a real project this would instead pull a
# versioned model + reference dataset from a model/artifact registry.
RUN python train_model.py

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
