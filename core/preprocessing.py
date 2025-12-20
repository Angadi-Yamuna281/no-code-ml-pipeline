from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder

def encode_target(target):
    if target.dtype == "object":
        le = LabelEncoder()
        return le.fit_transform(target)
    return target

def scale_features(X, option):
    if option == "Standardization":
        scaler = StandardScaler()
    elif option == "Normalization":
        scaler = MinMaxScaler()
    else:
        return X

    numeric_cols = X.select_dtypes(include="number").columns
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
    return X
