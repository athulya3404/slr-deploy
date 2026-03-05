import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

# Load dataset
# the CSV appears to be tab-separated, so specify the separator explicitly
# also use engine='python' to let pandas sniff if necessary
try:
    dataset = pd.read_csv("SLR.csv", sep='\t', engine='python')
except Exception:
    # fallback to default comma separation
    dataset = pd.read_csv("SLR.csv")

# Input and output
# ensure the expected columns exist
if 'Study_Hours' not in dataset.columns or 'Exam_Score' not in dataset.columns:
    raise ValueError(f"Dataset columns not found. Found: {list(dataset.columns)}")
X = dataset[['Study_Hours']]
y = dataset['Exam_Score']

# Train model
model = LinearRegression()
model.fit(X,y)

# Save model
# make sure models directory exists
import os
os.makedirs("models", exist_ok=True)
with open("models/slr_model.pkl","wb") as f:
    pickle.dump(model, f)

print("SLR model trained and saved successfully")