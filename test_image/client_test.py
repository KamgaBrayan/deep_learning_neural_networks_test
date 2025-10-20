import requests
import json

# Charger le JSON depuis un fichier
with open("C:\\Users\\brayanarmel\\Documents\\5GI\\TP\\deep_learning_engineering_test\\test_image\\test.json", "r") as f:
    data = json.load(f)

# Envoyer la requête POST
response = requests.post("http://127.0.0.1:5000/predict", json=data)

# Afficher la réponse
print(response.json())
