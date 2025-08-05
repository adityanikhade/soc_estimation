import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

data = pd.DataFrame({
    'Voltage': np.random.uniform(2.5, 4.2, 1000),
    'Current': np.random.uniform(-3, 3, 1000),
    'Temperature': np.random.uniform(20, 45, 1000),
    'Voltage_Avg': np.random.uniform(2.5, 4.2, 1000),
    'Current_Avg': np.random.uniform(-3, 3, 1000),
    'SOC': np.random.uniform(0, 1, 1000)
})

X = data[['Voltage', 'Current', 'Temperature', 'Voltage_Avg', 'Current_Avg']]
y = data['SOC']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    'RandomForest': RandomForestRegressor(n_estimators=100),
    'DecisionTree': DecisionTreeRegressor(),
    'SVR': SVR(kernel='rbf')
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    print(f'{name} - MSE: {mse:.4f}, MAE: {mae:.4f}')
