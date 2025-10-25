from lib_import import *


def extract_speech_feature(file_name, label=None, **kwargs):
    """
    Trích xuất đặc trưng MFCC + MEL từ audio file.
    """
    mfcc = kwargs.get("mfcc", True)
    mel = kwargs.get("mel", True)

    if os.path.exists(file_name):
        # X, sample_rate = librosa.load(file_name, duration=3, sr=None)
        # Load audio và chuẩn hóa
        X, sample_rate = librosa.load(file_name, sr=16000)

        # Chuẩn hóa âm lượng
        X = librosa.util.normalize(X)

        # Trim bỏ silent đầu & cuối
        X, _ = librosa.effects.trim(X, top_db=20)

        # Đệm im lặng để file về cùng độ dài
        desired_length = sample_rate * 3  # 3 giây
        if len(X) < desired_length:
            pad_len = desired_length - len(X)
            X = np.pad(X, (0, pad_len), mode='constant')
        else:
            X = X[:desired_length]

        result = {}

        if mfcc:
            mfccs = librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40)
            for i, mfcc_val in enumerate(mfccs):
                result[f"mfcc_{i}"] = np.mean(mfcc_val)

        if mel:
            mel_spec = librosa.feature.melspectrogram(y=X, sr=sample_rate)
            for i, mel_val in enumerate(mel_spec):
                result[f"mel_{i}"] = np.mean(mel_val)

        if label is not None:
            result["label"] = label
        return result
    return None


def create_model(shape, num_classes=4):
    """
    Model phân loại 4 người nói.
    """
    model = Sequential()
    model.add(Dense(256, input_shape=shape, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(256, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation="softmax"))

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.summary()
    return model


class myCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs={}):
        if logs.get('accuracy') and logs.get('accuracy') > 0.95:
            print("\n✅ Reached 95% accuracy! Stopping training.")
            self.model.stop_training = True


def features_dataframe(type_feature="speech"):
    """
    Đọc dữ liệu từ thư mục data/<speaker>/
    """
    speakers = ["nhut", "linh", "viet", "huy"]
    base_folder = "../data"
    feature_list = []

    for i, spk in enumerate(speakers):
        folder = os.path.join(base_folder, spk)
        if not os.path.exists(folder):
            continue
        for file_name in os.listdir(folder):
            if file_name.endswith(".wav"):
                path = os.path.join(folder, file_name)
                if type_feature == "speech":
                    features = extract_speech_feature(path, label=i, mfcc=True, mel=True)
                if features:
                    feature_list.append(features)

    df = pd.DataFrame(feature_list)
    print(f"✅ Extracted {len(df)} samples from {len(speakers)} speakers.")
    return df


def record_to_file_on_sec(filename, seconds):
    chunk = 1024
    sample_format = pyaudio.paInt16
    channels = 1
    fs = 16000

    p = pyaudio.PyAudio()
    print('🎙️ Recording...')
    stream = p.open(format=sample_format, channels=channels, rate=fs, frames_per_buffer=chunk, input=True)
    frames = []
    for _ in range(0, int(fs / chunk * seconds)):
        data = stream.read(chunk)
        frames.append(data)
    stream.stop_stream()
    stream.close()
    p.terminate()

    print('✅ Recording done.')
    wf = wave.open(filename, 'wb')
    wf.setnchannels(channels)
    wf.setsampwidth(p.get_sample_size(sample_format))
    wf.setframerate(fs)
    wf.writeframes(b''.join(frames))
    wf.close()
