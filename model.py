import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load
X_train = pd.read_csv('train_balanced.csv').drop('STATUS', axis=1).values
y_train = pd.read_csv('train_balanced.csv')['STATUS'].values
X_test = pd.read_csv('test.csv').drop('STATUS', axis=1).values
y_test = pd.read_csv('test.csv')['STATUS'].values

# 3.1 Train
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train, y_train)

dt = DecisionTreeClassifier(random_state=42, max_depth=10)  # Avoid overfit
dt.fit(X_train, y_train)

# 3.2 Save (best: DT, assume from eval)
with open('lr_model.pkl', 'wb') as f:
    pickle.dump(lr, f)
with open('dt_model.pkl', 'wb') as f:
    pickle.dump(dt, f)

# Load scaler/selector for API
import numpy as np
scaler = np.load('scaler.npy', allow_pickle=True).item()
selector = np.load('selector.npy', allow_pickle=True).item()

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('selector.pkl', 'wb') as f:
    pickle.dump(selector, f)

print("Models saved! Selected features:", [f'feature_{i}' for i in range(X_train.shape[1])])  # Use indices in API