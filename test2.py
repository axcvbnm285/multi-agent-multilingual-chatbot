from speechbrain.inference import foreign_class

emotion_classifier = foreign_class(
    source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    pymodule_file="custom_interface.py",
    classname="CustomEncoderWav2vec2Classifier",
    savedir="pretrained_models/emotion"
)

emotion = emotion_classifier.classify_file("03-01-05-01-01-01-01.wav")
print("Emotion:", emotion)
