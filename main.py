from matplotlib import pyplot as plt
import tensorflow as tf
import pandas as pd
import numpy as np

# Load dataset
dftrain = pd.read_csv('data/train.csv')
dftest = pd.read_csv('data/test.csv')
dfsubmission = pd.read_csv('data/gender_submission.csv')

# Labels
y_train = dftrain.pop('Survived')
y_test = dfsubmission.pop('Survived')

# Select useful features
FEATURES = ['Sex', 'Age', 'Fare', 'SibSp', 'Parch', 'Pclass']

dftrain = dftrain[FEATURES]
dftest = dftest[FEATURES]

# Convert categorical column
dftrain['Sex'] = dftrain['Sex'].map({'male': 0, 'female': 1})
dftest['Sex'] = dftest['Sex'].map({'male': 0, 'female': 1})

# Fill missing values
dftrain = dftrain.fillna(0)
dftest = dftest.fillna(0)

train_dataset = tf.data.Dataset.from_tensor_slices(
    (dftrain.values, y_train.values)
)

test_dataset = tf.data.Dataset.from_tensor_slices(
    (dftest.values, y_test.values)
)

train_dataset = train_dataset.shuffle(1000).batch(32)
test_dataset = test_dataset.batch(32)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(train_dataset, epochs=50)
loss, accuracy = model.evaluate(test_dataset)

print("Accuracy:", accuracy)

# Get predicted probabilities
probs = pd.Series(model.predict(test_dataset).flatten())

# Plot histogram
probs.plot(kind='hist', bins=20, title='Predicted probabilities')
plt.xlabel("Probability of survival")
plt.ylabel("Count")
plt.show()