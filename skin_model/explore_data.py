from google.cloud import storage

# Download without needing Google account
import requests
import json

# Download the metadata file first
url = "https://storage.googleapis.com/dx-scin-public-data/dataset/scin_labels.csv"
r = requests.get(url)
with open('dermaid/skin_model/data/scin_labels.csv', 'wb') as f:
    f.write(r.content)
print("Metadata downloaded!")