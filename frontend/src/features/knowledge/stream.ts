import { ApiError, requestResponse } from "./http";

interface Citation {
  document: string;
  title: string;
  section: string;
  version: string;
  page: number;
  effective: string;
  snippet: string;
}

export interface Answer {
  answer: string;
  refused: boolean;
  citations: Citation[];
}

export async function streamAnswer(question: string, token: string, signal: AbortSignal,
                                   onText: (text: string) => void): Promise<Answer> {
  const query = new URLSearchParams({ question });
  const response = await requestResponse(`/api/v1/ask/stream?${query}`, token,
    { accept: "text/event-stream", signal });
  const requestId = response.headers.get("X-Request-ID");
  const invalid = (message: string) => new ApiError(response.status, "invalid_stream", message, requestId);
  if (!response.body || !response.headers.get("content-type")?.startsWith("text/event-stream")) {
    throw invalid("The knowledge service did not return an answer stream.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      let boundary;
      while ((boundary = /\r?\n\r?\n/.exec(pending))) {
        const lines = pending.slice(0, boundary.index).split(/\r?\n/);
        pending = pending.slice(boundary.index + boundary[0].length);
        const event = lines.find(line => line.startsWith("event:"))?.slice(6).trim();
        if (event !== "delta" && event !== "answer") continue;
        const data = JSON.parse(lines.filter(line => line.startsWith("data:"))
          .map(line => line.slice(5).trimStart()).join("\n"));
        if (event === "delta" && typeof data?.text === "string") onText(data.text);
        else if (event === "answer" && typeof data?.answer === "string" && Array.isArray(data.citations)) return data;
        else throw invalid("The knowledge service sent an invalid answer event.");
      }
      if (done) throw invalid("The stream ended before the answer was complete. Please retry.");
    }
  } catch (err) {
    if (err instanceof ApiError || signal.aborted) throw err;
    throw invalid("The knowledge answer stream was interrupted. Please retry.");
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
