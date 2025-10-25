from pydub import AudioSegment

input_flac = "test.flac"
output_wav = "voice.wav"

# Load FLAC
audio = AudioSegment.from_file(input_flac, format="flac")

# Export WAV
audio.export(output_wav, format="wav")

print("✅ Đã chuyển đổi xong:", output_wav)
