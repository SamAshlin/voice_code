
import { useState } from "react";

import VoicePanel from "./components/VoicePanelWebSpeech";
//import VoicePanel from "./components/VoicePanel";
import IntentStatus from "./components/IntentStatus";
import CodeEditor from "./components/CodeEditor";
import { processInstruction } from "./services/api";

import "./App.css";

export default function App() {
  const [transcript, setTranscript] = useState("");
  const [code, setCode] = useState("x = 10\n");
  const [prediction, setPrediction] = useState(null);
  const [reason, setReason] = useState("");
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  const processVoice = async () => {
    if (!transcript.trim()) {
      setMessage("Please speak or enter an instruction.");
      return;
    }

    setLoading(true);
    setMessage("");
    setPreview(null);
    setPrediction(null);

    try {
      const result = await processInstruction({
        instruction: transcript,
        editor_code: code,
        language: "python",
        editor_revision: "1",
        local_edit_is_clear: true,
      });

      setPrediction(result.prediction);
      setReason(result.reason);

      if (result.success && result.preview?.valid) {
        setPreview(result.preview.preview);
        setMessage("Code proposal generated. Review before accepting.");
      } else {
        setMessage(result.reason || "Instruction was not authorized.");
      }
    } catch (error) {
      setMessage(error.message);
    } finally {
      setLoading(false);
    }
  };

  const acceptChanges = () => {
    if (!preview?.proposed_code) return;

    setCode(preview.proposed_code);
    setPreview(null);
    setMessage("Changes accepted.");
  };

  const rejectChanges = () => {
    setPreview(null);
    setMessage("Changes rejected.");
  };

  return (
    <div className="app">
      <header>
        <h2>VoiceCode</h2>
        <span>AI-powered voice coding assistant</span>
      </header>

      <main>
        <VoicePanel
          transcript={transcript}
          setTranscript={setTranscript}
        />

        <button
          className="generate-button"
          onClick={processVoice}
          disabled={loading}
        >
          {loading ? "Processing..." : "Generate Code"}
        </button>

        {message && <p className="message">{message}</p>}

        <IntentStatus
          prediction={prediction}
          reason={reason}
        />

        <CodeEditor code={code} onChange={setCode} />

        {preview && preview.proposed_code && (
          <div className="preview-card">
            <h3>Proposed Code Changes</h3>

            <p>{preview.explanation}</p>

            <CodeEditor
              code={preview.proposed_code}
              readOnly
            />

            <div className="actions">
              <button onClick={acceptChanges}>
                Accept Changes
              </button>

              <button onClick={rejectChanges}>
                Reject Changes
              </button>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
