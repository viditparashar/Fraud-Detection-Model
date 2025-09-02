import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X["OrigType"] = np.where(X["nameOrig"].str.startswith("C"), "Customer", "Merchant")
        X["DestType"] = np.where(X["nameDest"].str.startswith("C"), "Customer", "Merchant")
        X["relation"] = np.where(
            (X["OrigType"]=="Customer") & (X["DestType"]=="Customer"), "C2C", "C2M"
        )
        X["errorBalanceOrig"] = (X["oldbalanceOrg"] - X["amount"] - X["newbalanceOrig"])
        X["errorBalanceDest"] = (X["oldbalanceDest"] + X["amount"]) - X["newbalanceDest"]
        return X.drop(columns=[
            "nameOrig","nameDest","OrigType","DestType",
            "newbalanceOrig","oldbalanceOrg","newbalanceDest",
            "oldbalanceDest","isFlaggedFraud"
        ])
