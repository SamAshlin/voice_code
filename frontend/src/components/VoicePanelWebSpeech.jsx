import { useEffect, useRef, useState } from "react";

export default function VoicePanel({ transcript, setTranscript }) {
  const [listening, setListening] = useState(false);
  const recognitionRef = useRef(null);

  useEffect(() => {
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) return;

    const recognition = new SpeechRecognition();

    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = "en-IN";

    recognition.onresult = (event) => {
      let finalText = "";
      let interimText = "";

      for (let i = 0; i < event.results.length; i++) {
        const text = event.results[i][0].transcript;

        if (event.results[i].isFinal) {
          finalText += text + " ";
        } else {
          interimText += text;
        }
      }

      setTranscript(finalText + interimText);
    };

    recognition.onend = () => setListening(false);
    recognition.onerror = () => setListening(false);

    recognitionRef.current = recognition;

    return () => recognition.stop();
  }, [setTranscript]);

  const toggleRecording = () => {
    const recognition = recognitionRef.current;

    if (!recognition) {
      alert("Speech recognition is not supported in this browser.");
      return;
    }

    if (listening) {
      recognition.stop();
    } else {
      try {
        recognition.start();
        setListening(true);
      } catch {
        setListening(false);
      }
    }
  };

  return (
    <div className="voice-card">
      <div className="voice-top">
        <div>
          <h3>Voice Instructions</h3>
          <p>Speak your implementation instruction</p>
        </div>

        <span className={listening ? "recording" : "idle"}>
          {listening ? "Listening..." : "Not recording"}
        </span>
      </div>

      <button
        className="mic-button"
        onClick={toggleRecording}
      >
        {listening ? "Stop Recording" : "Start Speaking"}
      </button>

      <textarea
        className="transcript"
        value={transcript}
        onChange={(e) => setTranscript(e.target.value)}
        placeholder="Your spoken instruction will appear here..."
      />
    </div>
  );
}
