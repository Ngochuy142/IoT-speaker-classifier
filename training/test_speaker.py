from utils import *
from variable import *
from lib_import import *

speakers = ["nhut", "linh", "viet", "huy"]
model = load_model("model.h5")

print("\n🎙️ Vui lòng nói trong 5 giây...")
record_to_file_on_sec("demo.wav", 5)

print("✅ Ghi âm xong, đang phân tích...")
test_file = "demo.wav"
features = extract_speech_feature(test_file, mfcc=True, mel=True)
df = pd.DataFrame(features, index=[0])

x_new = scaler.transform(df)
prediction = model.predict(x_new)
pred_class = np.argmax(prediction)
confidence = np.max(prediction)

print("\n✅ Kết quả dự đoán:")
print(f"Người nói: {speakers[pred_class]}")
print(f"Độ chính xác: {confidence*100:.2f}%")
for i, spk in enumerate(speakers):
    print(f"   {spk:>5}: {prediction[0][i]*100:.2f}%")
