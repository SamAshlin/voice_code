
import { useRef, useState, useEffect } from "react";

const STT_WS_URL = "ws://127.0.0.1:8010/ws/transcribe";

export default function VoicePanel({ transcript, setTranscript }) {
  const [listening, setListening] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [status, setStatus] = useState("Not recording");
  const [interim, setInterim] = useState("");

  const socketRef = useRef(null);
  const streamRef = useRef(null);
  const audioContextRef = useRef(null);
  const processorRef = useRef(null);
  const sourceRef = useRef(null);
  const silentGainRef = useRef(null);

  const finalTextRef = useRef("");
  const startRequestedRef = useRef(false);
  const stopRequestedRef = useRef(false);
  const startedAudioRef = useRef(false);
  const stopTimerRef = useRef(null);

  // Stop browser microphone capture.
  const stopAudioCapture = async () => {
    if (processorRef.current) {
      processorRef.current.onaudioprocess = null;
      processorRef.current.disconnect();
      processorRef.current = null;
    }

    if (sourceRef.current) {
      sourceRef.current.disconnect();
      sourceRef.current = null;
    }

    if (silentGainRef.current) {
      silentGainRef.current.disconnect();
      silentGainRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (audioContextRef.current) {
      const context = audioContextRef.current;
      audioContextRef.current = null;

      if (context.state !== "closed") {
        await context.close();
      }
    }
  };

  // Convert browser Float32 audio into signed 16-bit PCM.
  const convertToPCM16 = (floatData) => {
    const pcm = new Int16Array(floatData.length);

    for (let i = 0; i < floatData.length; i++) {
      const sample = Math.max(-1, Math.min(1, floatData[i]));

      pcm[i] =
        sample < 0
          ? sample * 32768
          : sample * 32767;
    }

    return pcm;
  };

  // Send audio in the binary format expected by RealtimeSTT.
  const sendAudioPacket = (floatData, sampleRate) => {
    const socket = socketRef.current;

    if (!socket || socket.readyState !== WebSocket.OPEN) {
      return;
    }

    const pcm = convertToPCM16(floatData);

    const metadata = {
      sampleRate,
      channels: 1,
      format: "pcm_s16le",
      frames: pcm.length,
    };

    const metadataBytes = new TextEncoder().encode(
      JSON.stringify(metadata)
    );

    const audioBytes = new Uint8Array(
      pcm.buffer,
      pcm.byteOffset,
      pcm.byteLength
    );

    const packet = new Uint8Array(
      4 + metadataBytes.length + audioBytes.length
    );

    const view = new DataView(packet.buffer);

    view.setUint32(0, metadataBytes.length, true);

    packet.set(metadataBytes, 4);
    packet.set(audioBytes, 4 + metadataBytes.length);

    socket.send(packet.buffer);
  };

  // Start sending microphone audio after the server is ready.
  const startAudioCapture = async () => {
    if (startedAudioRef.current) return;

    try {
      const stream = streamRef.current;

      if (!stream) {
        throw new Error("Microphone stream is unavailable.");
      }

      const audioContext = new AudioContext();

      await audioContext.resume();

      const source = audioContext.createMediaStreamSource(stream);

      // ScriptProcessorNode is used here for a simple PCM streaming
      // implementation. AudioWorklet can replace it later.
      const processor = audioContext.createScriptProcessor(
        4096,
        1,
        1
      );

      const silentGain = audioContext.createGain();
      silentGain.gain.value = 0;

      processor.onaudioprocess = (event) => {
        if (stopRequestedRef.current) return;

        const input = event.inputBuffer.getChannelData(0);

        sendAudioPacket(
          input,
          audioContext.sampleRate
        );
      };

      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioContext.destination);

      audioContextRef.current = audioContext;
      sourceRef.current = source;
      processorRef.current = processor;
      silentGainRef.current = silentGain;

      startedAudioRef.current = true;

      setConnecting(false);
      setListening(true);
      setStatus("Listening...");
    } catch (error) {
      console.error("Microphone error:", error);
      setStatus(error.message || "Microphone error");
      await cleanup();
    }
  };

  // Close the WebSocket and release all audio resources.
  const cleanup = async () => {
    clearTimeout(stopTimerRef.current);

    await stopAudioCapture();

    const socket = socketRef.current;
    socketRef.current = null;

    if (
      socket &&
      socket.readyState !== WebSocket.CLOSED &&
      socket.readyState !== WebSocket.CLOSING
    ) {
      socket.close();
    }

    setListening(false);
    setConnecting(false);
    startedAudioRef.current = false;
    startRequestedRef.current = false;
  };

  // Start the recording session.
  const startRecording = async () => {
    try {
      setTranscript("");
      setInterim("");
      finalTextRef.current = "";

      stopRequestedRef.current = false;
      startedAudioRef.current = false;
      startRequestedRef.current = true;

      setConnecting(true);
      setStatus("Requesting microphone...");

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      streamRef.current = stream;

      setStatus("Connecting to RealtimeSTT...");

      const socket = new WebSocket(STT_WS_URL);
      socket.binaryType = "arraybuffer";

      socketRef.current = socket;

      socket.onopen = () => {
        setStatus("Connected. Loading speech model...");
      };

      socket.onmessage = async (event) => {
        let data;

        try {
          data = JSON.parse(event.data);
        } catch {
          return;
        }

        switch (data.type) {
          case "hello":
            setStatus("Session created. Waiting for model...");
            break;

          case "ready":
            setStatus("Speech model ready.");

            if (startRequestedRef.current) {
              socket.send(JSON.stringify({ type: "start" }));
              await startAudioCapture();
            }
            break;

          case "realtime": {
            const liveText = data.text || "";

            setInterim(liveText);

            setTranscript(
              finalTextRef.current +
              (finalTextRef.current && liveText ? " " : "") +
              liveText
            );

            break;
          }

          case "final": {
            const finalText = (data.text || "").trim();

            if (finalText) {
              finalTextRef.current +=
                (finalTextRef.current ? " " : "") + finalText;
            }

            setInterim("");
            setTranscript(finalTextRef.current);

            if (stopRequestedRef.current) {
              await cleanup();
              setStatus("Recording completed.");
            }

            break;
          }

          case "error":
            console.error("RealtimeSTT:", data);
            setStatus(data.message || "Speech recognition error");
            await cleanup();
            break;

          case "warning":
            console.warn("RealtimeSTT:", data);
            break;

          default:
            break;
        }
      };

      socket.onerror = () => {
        setStatus("WebSocket connection error.");
      };

      socket.onclose = () => {
        if (socketRef.current === socket) {
          socketRef.current = null;
          setListening(false);
          setConnecting(false);
          startedAudioRef.current = false;
          setInterim("");
        }
      };
    } catch (error) {
      console.error(error);
      setStatus(error.message || "Unable to start recording.");
      await cleanup();
    }
  };

  // Stop audio and ask RealtimeSTT to finalize the current utterance.
  const stopRecording = async () => {
    stopRequestedRef.current = true;
    startRequestedRef.current = false;

    setListening(false);
    setStatus("Finalizing transcription...");

    await stopAudioCapture();

    const socket = socketRef.current;

    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "stop" }));

      // Avoid leaving a session open indefinitely if no final event arrives.
      stopTimerRef.current = setTimeout(async () => {
        if (socketRef.current === socket) {
          await cleanup();
          setStatus("Recording stopped.");
        }
      }, 10000);
    } else {
      await cleanup();
      setStatus("Recording stopped.");
    }
  };

  useEffect(() => {
    return () => {
      clearTimeout(stopTimerRef.current);

      stopAudioCapture();

      const socket = socketRef.current;

      if (socket) {
        socket.close();
      }
    };
  }, []);

  return (
    <div className="voice-card">
      <div className="voice-top">
        <div>
          <h3>Voice Instructions</h3>
          <p>Speak your implementation instruction</p>
        </div>

        <span className={listening ? "recording" : "idle"}>
          {status}
        </span>
      </div>

      <button
        className="mic-button"
        onClick={listening || connecting ? stopRecording : startRecording}
        disabled={connecting && !socketRef.current}
      >
        {listening || connecting
          ? "Stop Recording"
          : "Start Speaking"}
      </button>

      <textarea
        className="transcript"
        value={transcript}
        onChange={(event) => {
          finalTextRef.current = event.target.value;
          setTranscript(event.target.value);
        }}
        placeholder="Your spoken instruction will appear here..."
      />

      {interim && (
        <p className="interim-text">
          Recognizing: {interim}
        </p>
      )}
    </div>
  );
}
