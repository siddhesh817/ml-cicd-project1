import os 
import joblib
from src.train import train_model

def test_model_training():
    train_model()
    # assert condition, "optional error message" 
    assert os.path.exists("models/model.pkl"),"Model file not found"
    
    model=joblib.load("models/model.pkl")
    assert hasattr(model,"predict"), "model does not have a predict method"
    
    
    