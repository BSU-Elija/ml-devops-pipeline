import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/twitter_bot_sample.csv")

X = df.drop("Bot", axis=1)
y = df["Bot"]

model = joblib.load("models/model.pkl")

predictions = model.predict(X)

accuracy = accuracy_score(y, predictions)

with open("outputs/evaluation_results.txt", "w") as f:
    f.write(f"Accuracy: {accuracy}")

print("Evaluation complete.")