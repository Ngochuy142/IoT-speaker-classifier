from utils import *
from lib_import import *

print("🔍 Extracting features...")
df = features_dataframe(type_feature="speech")
df.to_csv("data.csv", index=False)
print("✅ Saved data.csv with", len(df), "samples")

X = df.drop("label", axis=1).values
y = df["label"].values

scaler = MinMaxScaler()
X = scaler.fit_transform(X)
y = to_categorical(y, num_classes=4)

x_train, x_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
x_test, x_valid, y_test, y_valid = train_test_split(x_temp, y_temp, test_size=0.5, random_state=42)

print(f"Train: {x_train.shape}, Test: {x_test.shape}, Valid: {x_valid.shape}")
min_values = X.min()
max_values = X.max()
print("✅ Data preparation done.")
