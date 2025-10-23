import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib


df = pd.read_csv('prices.csv')


df['date'] = pd.to_datetime(df['date'])
df['days'] = (df['date'] - df['date'].min()).dt.days

#
X = df[['days']]
y = df[['k18', 'k21', 'k22', 'traditional']]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(X_train, y_train)


joblib.dump(model, 'gold_price_model.pkl')


print("Model trained successfully!")
print("Training Score:", model.score(X_train, y_train))
print("Test Score:", model.score(X_test, y_test))
