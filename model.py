import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("breast-cancer.csv")


# print(df.head())
# print(df.shape)
# print(df["diagnosis"].value_counts())

y=(df['diagnosis'] == 'M').astype(int).values
# print(y.shape)
X = df.drop(columns=['diagnosis','id']).values
# print(X.shape)

# print(type(X), X.dtype)
# print(np.unique(y, return_counts=True))

np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.2 * len(X))

train_idx, test_idx=idx[split:],idx[:split]

X_train,y_train = X[train_idx], y[train_idx]
X_test , y_test = X[test_idx], y[test_idx]

# print(X_train.shape, y_train.shape)
# print(X_test.shape, y_test.shape)

# print(X_train.mean(axis=0)[:3], X_train.std(axis=0)[:3])
# print(X_test.mean(axis=0)[:3])

mu = X_train.mean(axis=0)
sigma = X_train.std(axis=0)

# print(mu,sigma)

X_train = (X_train - mu)/sigma
X_test = (X_test - mu)/sigma

# print(mu.shape, sigma.shape)
# print(X_train.mean(axis=0)[:3], X_train.std(axis=0)[:3])
# print(X_test.mean(axis=0)[:3])
# print(y_train.mean(), y_test.mean())

def sigmoid(z):
    return 1/(1+ np.exp(-z))

def predict_prob(X,w,b):
    return sigmoid(np.dot(X,w)+b)

def predict(X,w,b,threshold = 0.5):
    probs = predict_prob(X,w,b)
    return (probs >= threshold).astype(int)

w = np.zeros(X_train.shape[1])
b = 0.0
# z = predict_prob(X_train,w,b)
# print(w.shape)
# print(sigmoid(np.array([-10, 0, 10])))
# probs = predict_prob(X_train, w, b)
# print(probs.shape, probs[:5])
# print((predict(X_train, w, b) == y_train).mean())
def compute_loss(y,p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    loss = y*np.log(p)+(1-y)*np.log(1-p)
    return -np.mean(loss)
# p = predict_prob(X_train,w,b)
# print(compute_loss(y_train, p))

def gradient_descent(X,y,w,b,alpha,itr,C=1.0):
    losses = []   
    for i in range(itr):
        p = predict_prob(X,w,b)
        loss = compute_loss(y,p)
        losses.append(loss)
        err = p - y
        dj_dw = X.T @ err / len(y) + w/(C*len(y))
        dj_db = np.mean(err)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
    return w , b, losses



w , b, losses = gradient_descent(X_train, y_train,w,b,0.1,10000)
model = LogisticRegression(C=1.0, max_iter=10000)
model.fit(X_train, y_train)

sk_predict = model.predict(X_test)
my_predict = predict(X_test,w,b)

# print(w.shape)
# print(losses[0], losses[-1])
# print((predict(X_train, w, b) == y_train).mean())
# print((predict(X_test, w, b) == y_test).mean())

print("My model:", (my_predict == y_test).mean())
print("sklearn:", (sk_predict == y_test).mean())
print("Agreement:", (my_predict == sk_predict).mean())
# print("Max weight difference:", np.abs(w - model.coef_[0]).max())
# print("Bias:", b, model.intercept_[0])


def evaluate(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    precision = tp / (tp+fp)
    recall = tp/(tp+fn)
    f1 = (2*precision * recall)/(precision + recall)
    print("TN FP:", tn, fp)
    print("FN TP:", fn, tp)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
evaluate(y_test , predict(X_test,w,b))

cols = [0,7]  # radius_mean, concave points_mean
X2_train, X2_test = X_train[:,cols], X_test[:,cols]

w2 , b2, losses2 = gradient_descent(X2_train, y_train,np.zeros(2) ,0.0,0.1,10000)
for label, color, name in [(0, "blue", "Benign"), (1, "red", "Malignant")]:
    mask = y_test == label
    plt.scatter(X2_test[mask, 0], X2_test[mask, 1], c=color, label=name)
x1 = np.linspace(X2_test[:, 0].min(), X2_test[:, 0].max(), 100)
x2 = -(w2[0] * x1 + b2) / w2[1]

# plt.plot(x1, x2, "k--", label="Decision boundary")
# plt.xlabel("radius_mean (scaled)")
# plt.ylabel("concave points_mean (scaled)")
# plt.legend()
# plt.show()

# print("Two-feature accuracy:", (predict(X2_test, w2, b2) == y_test).mean())

folds = np.array_split(idx,5)
scores = []
for k in range(5): #K - fold cross validation
    te = folds[k]
    tr = np.concatenate([folds[i] for i in range(5) if i != k])
    # print(tr.shape)
    mu_k = X[tr].mean(axis=0)
    sigma_k = X[tr].std(axis=0)

    A_tr = (X[tr] - mu_k)/sigma_k
    A_te = (X[te] - mu_k)/sigma_k
    

    w_k , b_k, _ = gradient_descent(A_tr, y[tr], np.zeros(X.shape[1]),0.0, 0.1, 10000)

    accuracy_k = (predict(A_te,w_k,b_k) == y[te]).mean()
    scores.append(accuracy_k)
    print("Fold ", k+1, accuracy_k)

print("Mean: ",np.mean(scores), "Std: ", np.std(scores) )

features = df.drop(columns=["diagnosis", "id"]).columns.to_numpy(dtype=str)
np.savez("model.npz", w=w, b=b,mu=mu ,sigma = sigma, features = features)

saved = np.load("model.npz")
print(saved["w"].shape, saved["b"], saved["mu"].shape, saved["sigma"].shape, saved["features"][:3])