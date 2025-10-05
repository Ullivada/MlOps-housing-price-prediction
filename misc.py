import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def load_data():
    """Load Boston housing dataset from the original repo as instructed in the assignment."""
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
    # reconstruct data and target following instructions
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
                     'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
    df = pd.DataFrame(data, columns=feature_names)
    df['MEDV'] = target
    return df

def preprocess_data(df, test_size=0.2, random_state=42):
    """Simple preprocessing: split into train and test. This function is intentionally generic."""
    X = df.drop('MEDV', axis=1)
    y = df['MEDV']
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def train_model(model, X_train, y_train):
    """Train the supplied sklearn-like model and return it."""
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate model and return MSE (scalar)."""
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    return mse

if __name__ == '__main__':
    # quick smoke test (won't run during CI necessarily)
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print('Loaded data shape:', df.shape)
