import type { IncomingMessage, ServerResponse } from "node:http";
import { GoogleGenAI, Type } from "@google/genai";

const GEMINI_MODEL = "gemini-3.1-flash-lite";

interface VercelRequest extends IncomingMessage {
  method?: string;
  body?: unknown;
}

interface VercelResponse extends ServerResponse {
  status?: (code: number) => VercelResponse;
  json?: (data: unknown) => void;
}

interface AnalyzeResumeBody {
  targetRole?: unknown;
  jobDescription?: unknown;
  fileKind?: unknown;
  fileContent?: unknown;
}

function sendJson(
  res: VercelResponse,
  statusCode: number,
  payload: unknown
): void {
  if (typeof res.status === "function") {
    const statusRes = res.status(statusCode);
    if (statusRes && typeof statusRes.json === "function") {
      statusRes.json(payload);
      return;
    }
  }
  res.statusCode = statusCode;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(JSON.stringify(payload));
}

async function readJsonBody(req: VercelRequest): Promise<AnalyzeResumeBody> {
  if (req.body !== undefined && req.body !== null) {
    if (typeof req.body === "string") {
      return (JSON.parse(req.body) || {}) as AnalyzeResumeBody;
    }
    if (typeof req.body === "object") {
      return req.body as AnalyzeResumeBody;
    }
  }

  const chunks: Uint8Array[] = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  const raw = Buffer.concat(chunks).toString("utf8").trim();
  if (!raw) return {};
  return JSON.parse(raw) as AnalyzeResumeBody;
}

function getHttpStatusFromError(err: unknown): number {
  if (typeof err === "object" && err !== null && "status" in err) {
    const status = Number((err as { status?: unknown }).status);
    if (Number.isInteger(status) && status >= 400 && status < 600) {
      return status;
    }
  }
  return 500;
}

function getErrorMessage(err: unknown): string {
  if (err instanceof Error && err.message) {
    try {
      const parsed = JSON.parse(err.message);
      if (parsed?.error?.message) {
        return String(parsed.error.message);
      }
    } catch {
      // Plain text error message
    }
    return err.message;
  }
  return "An unexpected error occurred while analyzing the resume.";
}

async function generateWithRetry<T>(
  fn: () => Promise<T>,
  maxRetries = 2
): Promise<T> {
  let attempt = 0;
  while (true) {
    try {
      return await fn();
    } catch (err) {
      const status = getHttpStatusFromError(err);
      if ((status === 429 || status === 503) && attempt < maxRetries) {
        attempt += 1;
        const delayMs = 600 * Math.pow(2, attempt - 1);
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      throw err;
    }
  }
}

export default async function handler(
  req: VercelRequest,
  res: VercelResponse
): Promise<void> {
  if (req.method === "OPTIONS") {
    res.statusCode = 204;
    res.end();
    return;
  }

  if (req.method !== "POST") {
    sendJson(res, 405, { error: "Method not allowed. Use POST." });
    return;
  }

  if (!process.env.GEMINI_API_KEY) {
    sendJson(res, 500, {
      error:
        "GEMINI_API_KEY is not configured on the server. Add GEMINI_API_KEY to your environment variables and redeploy.",
    });
    return;
  }

  let body: AnalyzeResumeBody;
  try {
    body = await readJsonBody(req);
  } catch {
    sendJson(res, 400, { error: "Invalid JSON request body." });
    return;
  }

  const targetRole =
    typeof body.targetRole === "string" ? body.targetRole.trim() : "";
  const jobDescription =
    typeof body.jobDescription === "string" ? body.jobDescription.trim() : "";
  const fileKind = body.fileKind;
  const fileContent =
    typeof body.fileContent === "string" ? body.fileContent.trim() : "";

  if (!targetRole || targetRole.length > 200) {
    sendJson(res, 400, {
      error: "Please provide a valid Target Job Role (1–200 characters).",
    });
    return;
  }

  if (fileKind !== "pdf" && fileKind !== "txt") {
    sendJson(res, 400, {
      error: "Unsupported resume format. Please upload a .pdf or .txt file.",
    });
    return;
  }

  if (!fileContent) {
    sendJson(res, 400, {
      error: "The uploaded resume content is empty.",
    });
    return;
  }

  const promptSections = [
    `Evaluate the attached resume specifically for the target job role: "${targetRole}".`,
  ];

  if (jobDescription) {
    promptSections.push(
      "Use the following job description as the primary benchmark for skills, keywords, and experience expectations:\n" +
        jobDescription.slice(0, 20000)
    );
  } else {
    promptSections.push(
      "Evaluate against industry-standard technical, domain, and impact expectations for this target role."
    );
  }

  promptSections.push(
    "Return a strict JSON object with these exact keys:\n" +
      "- matchScore: integer from 0 to 100 reflecting realistic fit.\n" +
      '- scoreLabel: concise fit rating string (e.g. "Strong Match", "Moderate Match", "Needs Tailoring").\n' +
      "- executiveSummary: 2 to 3 concise sentences summarizing key strengths and overall fit.\n" +
      "- matchingSkills: array of strings listing relevant skills found in the resume.\n" +
      "- missingSkills: array of strings listing critical keywords or skills missing for the target role.\n" +
      '- actionableImprovements: array of 4 to 6 objects, each with "title" (short heading) and "advice" (specific, actionable rewrite or improvement tip referencing the resume).'
  );

  const parts: Array<
    { inlineData: { mimeType: string; data: string } } | { text: string }
  > = [];

  if (fileKind === "pdf") {
    parts.push({
      inlineData: {
        mimeType: "application/pdf",
        data: fileContent,
      },
    });
    parts.push({ text: promptSections.join("\n\n") });
  } else {
    promptSections.push("Resume Content:\n---\n" + fileContent + "\n---");
    parts.push({ text: promptSections.join("\n\n") });
  }

  try {
    const ai = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });

    const response = await generateWithRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: { parts },
        config: {
          systemInstruction:
            "You are an expert technical recruiter and career coach. Provide accurate, constructive, evidence-based resume evaluations.",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              matchScore: { type: Type.INTEGER },
              scoreLabel: { type: Type.STRING },
              executiveSummary: { type: Type.STRING },
              matchingSkills: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
              missingSkills: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
              actionableImprovements: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    title: { type: Type.STRING },
                    advice: { type: Type.STRING },
                  },
                  required: ["title", "advice"],
                },
              },
            },
            required: [
              "matchScore",
              "scoreLabel",
              "executiveSummary",
              "matchingSkills",
              "missingSkills",
              "actionableImprovements",
            ],
          },
        },
      })
    );

    const rawText = (response.text ?? "").trim();
    if (!rawText) {
      sendJson(res, 502, {
        error: "Gemini returned an empty response. Please try again.",
      });
      return;
    }

    const cleanedJson = rawText
      .replace(/^```json\s*/i, "")
      .replace(/^```\s*/i, "")
      .replace(/```$/i, "")
      .trim();

    const parsed = JSON.parse(cleanedJson);
    sendJson(res, 200, parsed);
  } catch (err) {
    const status = getHttpStatusFromError(err);
    sendJson(res, status, {
      error: getErrorMessage(err),
    });
  }
}
