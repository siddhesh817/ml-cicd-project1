import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os

def train_model():
    # create a simple dataset 
    data=pd.DataFrame({
    'x':[1,2,3,4,5],
    'y':[2.2,4.1,6.0,8.1,10.2]
    })

    x=data[['x']]
    y=data['y']

    lr=LinearRegression()

    lr.fit(x,y)


# saving the model

    os.makedirs("models",exist_ok=True)
    joblib.dump(lr,"models/model.pkl")
    print("Model trained and saved")


if __name__=="__main__":
    train_model()