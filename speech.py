
import speech_recognition as sr

recognizer = sr.Recognizer()

with sr.AudioFile("file.wav") as source:
    print("Reading audio...")
    audio = recognizer.record(source)

try:
    text = recognizer.recognize_google(audio)

    print("\nTranscription:")
    print(text)

except sr.UnknownValueError:
    print("Speech not understood")

except sr.RequestError as e:
    print("API Error:", e)
