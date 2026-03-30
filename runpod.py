import requests
from app_settings import settings
url = "https://rest.runpod.io/v1/openapi.json"
headers = {"Authorization": settings.runpod_key}
response = requests.get(url, headers=headers)
print(response.json())