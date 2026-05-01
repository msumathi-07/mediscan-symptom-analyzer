#!/bin/bash
set -e

echo "================================================"
echo " MediScan - Build and Run Script"
echo "================================================"

echo "Step 1: Building Docker image..."
docker build -t mediscan-symptom-analyzer .

echo "Step 2: Stopping any existing container..."
docker rm -f mediscan-app 2>/dev/null || true

echo "Step 3: Running container..."
docker run -d \
  -p 5000:5000 \
  -e GROQ_API_KEY=$GROQ_API_KEY \
  --name mediscan-app \
  mediscan-symptom-analyzer

echo ""
echo "Done! App is live at http://localhost:5000"
echo "Test: curl http://localhost:5000/health"