import librosa
import numpy as np


def extract_features(file_name):
    try:
        # Load audio file
        audio, sample_rate = librosa.load(file_name, sr=22050)

        features = []

        # 1. MFCC (40) - captures tone/timbre
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        features.extend(np.mean(mfccs.T, axis=0))

        # 2. MFCC Delta (40) - captures rate of change
        mfccs_delta = librosa.feature.delta(mfccs)
        features.extend(np.mean(mfccs_delta.T, axis=0))

        # 3. Chroma (12) - captures pitch content
        chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
        features.extend(np.mean(chroma.T, axis=0))

        # 4. Mel Spectrogram (40) - captures energy distribution
        mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=40)
        features.extend(np.mean(mel.T, axis=0))

        # 5. Zero Crossing Rate (1) - captures noisiness
        zcr = librosa.feature.zero_crossing_rate(y=audio)
        features.append(np.mean(zcr))

        # 6. RMS Energy (1) - captures loudness
        rms = librosa.feature.rms(y=audio)
        features.append(np.mean(rms))

        # 7. Spectral Centroid (1) - captures brightness
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)
        features.append(np.mean(centroid))

        # 8. Spectral Rolloff (1) - captures frequency rolloff
        rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate)
        features.append(np.mean(rolloff))

        return np.array(features)  # Total: 40+40+12+40+1+1+1+1 = 136 features

    except Exception as e:
        print("\n❌ Error for file:", file_name)
        print("👉 Actual error message:", str(e))
        return None


# Keep old function for backward compatibility with app.py
def extract_mfcc(file_name):
    return extract_features(file_name)