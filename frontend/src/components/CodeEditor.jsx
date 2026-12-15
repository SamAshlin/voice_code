
export default function CodeEditor({ code, onChange, readOnly = false }) {
  return (
    <div className="editor">
      <div className="editor-header">
        <span>Python Editor</span>
        <span>● Code</span>
      </div>

      <textarea
        className="code-area"
        value={code}
        onChange={(e) => onChange?.(e.target.value)}
        readOnly={readOnly}
        spellCheck="false"
        placeholder="Your code will appear here..."
      />
    </div>
  );
}
