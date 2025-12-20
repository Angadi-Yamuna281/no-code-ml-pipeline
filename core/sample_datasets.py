import pandas as pd
from sklearn.datasets import load_iris

def load_iris_dataset():
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["species"] = iris.target_names[iris.target]
    df.drop(columns=["target"], inplace=True)
    return df
