import "dotenv/config";
import express from "express";
import type { Request, Response } from "express";
import fs from "fs";
import path from "path";
import { GoogleGenAI, Type } from "@google/genai";

function getPort(): number {
  const portFlagIndex = process.argv.indexOf("--port");
  if (portFlagIndex !== -1 && process.argv[portFlagIndex + 1]) {
    const cliPort = Number(process.argv[portFlagIndex + 1]);
    if (Number.isInteger(cliPort) && cliPort > 0) {
      return cliPort;
    }
  }
  const envPort = Number(process.env.PORT);
  if (Number.isInteger(envPort) && envPort > 0 && envPort !== 8080) {
    return envPort;
  }
  return process.env.NODE_ENV === "production" && Number.isInteger(envPort)
    ? envPort
    : 3000;
}

const PORT = getPort();
const GEMINI_MODEL = "gemini-3.1-flash-lite";

function getAiClient(): GoogleGenAI {
  return new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

interface AnalyzeResumeBody {
  targetRole?: unknown;
  jobDescription?: unknown;
  fileKind?: unknown;
  fileContent?: unknown;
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
      // Not a JSON string, return raw message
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

async function startServer() {
  const app = express();

  app.use(express.json({ limit: "25mb" }));

  app.get("/api/health", (_req: Request, res: Response) => {
    res.json({ ok: true, model: GEMINI_MODEL });
  });

  app.post("/api/analyze-resume", async (req: Request, res: Response) => {
    if (!process.env.GEMINI_API_KEY) {
      res.status(500).json({
        error:
          "GEMINI_API_KEY is not configured. Please attach a Gemini API key in Settings > Secrets.",
      });
      return;
    }

    const body = (req.body || {}) as AnalyzeResumeBody;
    const targetRole =
      typeof body.targetRole === "string" ? body.targetRole.trim() : "";
    const jobDescription =
      typeof body.jobDescription === "string"
        ? body.jobDescription.trim()
        : "";
    const fileKind = body.fileKind;
    const fileContent =
      typeof body.fileContent === "string" ? body.fileContent.trim() : "";

    if (!targetRole || targetRole.length > 200) {
      res.status(400).json({
        error: "Please provide a valid Target Job Role (1–200 characters).",
      });
      return;
    }

    if (fileKind !== "pdf" && fileKind !== "txt") {
      res.status(400).json({
        error: "Unsupported resume format. Please upload a .pdf or .txt file.",
      });
      return;
    }

    if (!fileContent) {
      res.status(400).json({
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
      | { inlineData: { mimeType: string; data: string } }
      | { text: string }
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
      const ai = getAiClient();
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
        res.status(502).json({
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
      res.json(parsed);
    } catch (err) {
      const status = getHttpStatusFromError(err);
      res.status(status).json({
        error: getErrorMessage(err),
      });
    }
  });

  app.use("/api", (_req: Request, res: Response) => {
    res.status(404).json({ error: "API route not found." });
  });

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req: Request, res: Response) => {
      const indexPath = path.join(distDir, "index.html");
      if (fs.existsSync(indexPath)) {
        res.sendFile(indexPath);
      } else {
        res.status(404).send("Not Found");
      }
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
