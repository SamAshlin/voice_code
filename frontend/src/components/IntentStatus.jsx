
export default function IntentStatus({ prediction, reason }) {
  if (!prediction) return null;

  const intent = prediction.predicted_intent;

  const colors = {
    IMPLEMENTATION: "#22c55e",
    PROBLEM_LEVEL: "#ef4444",
    EXPLANATION: "#3b82f6",
    AMBIGUOUS: "#f59e0b",
  };

  return (
    <div className="intent-card">
      <div className="intent-heading">ML Classification</div>

      <div className="intent-result">
        <span style={{ color: colors[intent] || "#fff" }}>
          {intent}
        </span>

        <span>
          {(prediction.confidence * 100).toFixed(2)}%
        </span>
      </div>

      <div className="intent-reason">
        Authorization: {reason}
      </div>
    </div>
  );
}
