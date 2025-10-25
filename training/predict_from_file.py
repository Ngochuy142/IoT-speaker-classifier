from lib_import import *
from utils import *

speakers = ["nhut", "linh", "viet", "huy"]

model = load_model("model.h5")

df = pd.read_csv("data.csv")
X = df.drop("label", axis=1).values
scaler = MinMaxScaler()
scaler.fit(X)

test_file = "voice.wav" 

print(f"🎧 Đang đọc file: {test_file}")
features = extract_speech_feature(test_file, mfcc=True, mel=True)
df_feat = pd.DataFrame(features, index=[0])

x_new = scaler.transform(df_feat)
prediction = model.predict(x_new)
pred_class = np.argmax(prediction)
confidence = np.max(prediction)

print("\n✅ Kết quả dự đoán:")
print(f"Người nói: {speakers[pred_class]}")
print(f"Độ chính xác: {confidence*100:.2f}%")

for i, spk in enumerate(speakers):
    print(f"   {spk:>5}: {prediction[0][i]*100:.2f}%")
