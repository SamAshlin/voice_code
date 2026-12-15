
const API_URL = "http://127.0.0.1:8000";

export async function processInstruction(data) {
  const response = await fetch(
    `${API_URL}/api/process-instruction`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(data),
    }
  );

  const result = await response.json();

  if (!response.ok) {
    throw new Error(result.detail || "Backend request failed");
  }

  return result;
}
