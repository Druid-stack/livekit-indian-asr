import whisper
import numpy as np
import os

class ModernIndianASR:
    def __init__(self):
        print("Loading Whisper model...")
        self.whisper = whisper.load_model("base")
        
    def transcribe_audio_file(self, audio_file_path):
        result = self.whisper.transcribe(audio_file_path)
        return result["text"]
        
    def test_with_sample_audio(self):
        sample_files = ["./legacy_audio/sample1.wav", "./legacy_audio/sample2.wav"]
        for audio_file in sample_files:
            if os.path.exists(audio_file):
                print(f"Testing {audio_file}:")
                result = self.transcribe_audio_file(audio_file)
                print(f"Transcription: {result}")
            else:
                print(f"File {audio_file} not found")

if __name__ == "__main__":
    asr = ModernIndianASR()
    asr.test_with_sample_audio()
