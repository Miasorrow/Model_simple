import requests
import pandas as pd

BASE_URL = "http://127.0.0.1:8000"
df_test = pd.read_csv("data_test.csv")
results = []

for _, row in df_test.iterrows():
    data = {"A": float(row["A"]), "B": float(row["B"])}
    
    resp_y = requests.post(f"{BASE_URL}/predict", json=data).json()
    resp_c = requests.post(f"{BASE_URL}/classe", json=data).json()
    
    results.append({
        "A": row["A"],
        "B": row["B"],
        "Y_pred": resp_y.get("prediction", None),
        "cluster": resp_c.get("cluster", None)
    })

df_result = pd.DataFrame(results)
df_result.to_csv("resultats_api.csv", index=False)
print(df_result)