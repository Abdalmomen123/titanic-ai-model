🚢 Titanic Survival Prediction (TensorFlow / Keras)

📌 Project Overview

This project builds a machine learning classification model using
TensorFlow 2.x and Keras to predict passenger survival on the Titanic
dataset.

The goal is to demonstrate a complete ML workflow including: - Data
preprocessing - Feature engineering - Neural network modeling - Model
evaluation - Prediction visualization

This implementation uses modern TensorFlow (Keras API) instead of the
deprecated Estimator API.

------------------------------------------------------------------------

🧠 Model Summary

Type: Binary Classification
Framework: TensorFlow 2.x (Keras)
Optimizer: Adam
Loss Function: Binary Crossentropy
Evaluation Metric: Accuracy

Example Architecture:

-   Dense Layer (16 units, ReLU)
-   Dense Output Layer (1 unit, Sigmoid)

The output layer produces a probability between 0 and 1 representing
survival likelihood.

------------------------------------------------------------------------

📂 Project Structure

project/ │ ├── data/ │ ├── train.csv │ ├── test.csv │ └──
gender_submission.csv │ ├── model.py └── README.txt

------------------------------------------------------------------------

📊 Dataset

Dataset: Titanic (Kaggle)

Target Variable: Survived - 0 = Did not survive - 1 = Survived

Key Features: - Age - Sex - Passenger Class (Pclass) - Fare - SibSp -
Parch

------------------------------------------------------------------------

⚙️ Installation

Create a virtual environment:

python -m venv .venv

Activate it (Windows):

.venv

Install dependencies:

pip install tensorflow pandas numpy matplotlib ipython six

------------------------------------------------------------------------

🚀 How to Run

1.  Place CSV files inside the data/ folder.
2.  Activate virtual environment.
3.  Run:

python model.py

------------------------------------------------------------------------

🔄 Workflow Explanation

1️⃣ Data Loading

CSV files are loaded using pandas.

2️⃣ Preprocessing

-   Missing values handled using fillna()
-   Categorical features encoded numerically

3️⃣ Model Compilation

model.compile(): - optimizer=‘adam’ - loss=‘binary_crossentropy’ -
metrics=[‘accuracy’]

4️⃣ Training

model.fit(): - epochs define how many full passes over dataset -
batch_size controls update frequency

5️⃣ Evaluation

model.evaluate() returns: - Loss - Accuracy

6️⃣ Prediction

model.predict() outputs survival probabilities.

------------------------------------------------------------------------

📈 Example Performance

Typical accuracy on Titanic dataset: ~80–85%

Performance depends on: - Feature engineering - Hyperparameter tuning -
Network architecture

------------------------------------------------------------------------

🛠 Possible Improvements

-   Normalize numerical features
-   Hyperparameter tuning
-   Add more hidden layers
-   Use dropout for regularization
-   Implement cross-validation
-   Add ROC curve evaluation

------------------------------------------------------------------------

🎯 Learning Outcomes

This project demonstrates:

-   Neural network fundamentals
-   Binary classification
-   TensorFlow 2.x Keras workflow
-   Data preprocessing techniques
-   Practical ML pipeline structure

------------------------------------------------------------------------

👤 Author

Abd almomen Mohammed

------------------------------------------------------------------------

📄 License

Free for educational and portfolio use.
