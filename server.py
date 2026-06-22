import os
from flask import Flask, request, jsonify
import librosa
import numpy as np

app = Flask(__name__)

@app.route("/analyze", methods=["POST"])
def analyze():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file"}), 400
    
    file = request.files["audio"]
    file.save("temp.mp3")
    
    y, sr = librosa.load("temp.mp3")
    
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beats, sr=sr).tolist()
    
    rms = librosa.feature.rms(y=y)[0]
    intensidad_max = np.max(rms)
    intensidad_normalizada = (rms / intensidad_max).tolist()
    
    intervalos_sonido = librosa.effects.split(y, top_db=40)
    silencios = []
    for i in range(len(intervalos_sonido) - 1):
        inicio = librosa.samples_to_time(intervalos_sonido[i][1], sr=sr)
        fin = librosa.samples_to_time(intervalos_sonido[i+1][0], sr=sr)
        silencios.append({"inicio": inicio, "fin": fin})
    
    return jsonify({
        "bpm": round(float(tempo[0]), 2),
        "beats": [round(t, 3) for t in beat_times],
        "amplitude": [round(i, 3) for i in intensidad_normalizada],
        "silence": silencios
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)