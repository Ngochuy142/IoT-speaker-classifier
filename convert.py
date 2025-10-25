import os
import soundfile as sf  

base_dir = "data"  

for person in os.listdir(base_dir):
    person_path = os.path.join(base_dir, person)
    if os.path.isdir(person_path):
        flac_files = sorted([f for f in os.listdir(person_path) if f.endswith(".flac")])

        for i, filename in enumerate(flac_files):
            flac_path = os.path.join(person_path, filename)
            wav_path = os.path.join(person_path, f"{i}.wav")

            # Đọc file FLAC
            data, samplerate = sf.read(flac_path)
            # Ghi ra file WAV
            sf.write(wav_path, data, samplerate)

            # # Xóa file flac cũ 
            # os.remove(flac_path)

        print(f"✅ Đã đổi tên & chuyển {len(flac_files)} file trong thư mục: {person}")
