import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Load dataset
dataset = pd.read_csv("cardata.csv")

# Use Kms_Driven instead of Present_Price
X = dataset[['Kms_Driven']]
y = dataset['Selling_Price']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Polynomial transformation
poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)

# Train model
model = LinearRegression()
model.fit(X_train_poly, y_train)

# Save model
pickle.dump((poly, model), open("model.pkl", "wb"))
