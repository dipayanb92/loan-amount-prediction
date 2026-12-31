FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (separate layer) so Docker only re-installs
# them when requirements.txt itself changes, not on every code edit.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the application code and the model file.
COPY api.py .
COPY model/ ./model/

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
