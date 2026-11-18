"""
LeafDoc - Frontend Client Configuration
========================================
"""

import os

# URL de l'API REST FastAPI
API_BASE_URL = os.getenv("LEAFDOC_API_URL", "http://localhost:8000")
API_PREDICT_ENDPOINT = f"{API_BASE_URL}/api/v1/predict"
API_HEALTH_ENDPOINT = f"{API_BASE_URL}/api/v1/health"
API_DISEASES_ENDPOINT = f"{API_BASE_URL}/api/v1/diseases"

