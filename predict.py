import numpy as np
import pandas as pd

saved = np.load("model.npz")
w, b, mu , sigma, features = saved["w"], saved["b"], saved["mu"], saved["sigma"], saved["features"]

def predict(df):
    X = df[features].to_numpy(dtype = float)
    X_scaled = (X - mu)/sigma
    z = np.dot(X_scaled,w)+b 
    return 1/(1+np.exp(-z))


if __name__ == "__main__":
    data = pd.read_csv("breast-cancer.csv")
    samples = data.iloc[[0,19,20,21,22]]
    probs = predict(samples)

    for actual, p in zip(samples["diagnosis"], probs):
        label = "Malignant" if p >= 0.5 else "Benign"
        print(actual, label, round(float(p), 4))

