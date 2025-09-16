import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dummy structured dataset
X = np.random.rand(1000, 10)   # 1000 samples, 10 features
y = np.random.randint(0, 2, 1000)  # Binary labels (0/1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ANN model
model = Sequential([
    Dense(16, activation='relu', input_dim=10),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')   # sigmoid for binary classification
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)

# Evaluate
y_pred = (model.predict(X_test) > 0.5).astype("int32")
print("Accuracy:", accuracy_score(y_test, y_pred))
