import { errorText, record, text } from "./types";
import type { Artifact, CapabilityResponse, Job, JobRequest, Upload } from "./types";

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...init, cache: "no-store" });
  const mime = response.headers.get("content-type") || "";
  if (!mime.includes("json")) {
    if (!response.ok) throw new Error("Request failed (" + response.status + ")");
    throw new Error("Workbench service returned a response the app could not read.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(errorText(data) || "Request failed (" + response.status + ")");
  return data as T;
}

const post = (value: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(value),
});

export function capabilities() {
  return json<CapabilityResponse>("/api/capabilities");
}

export async function listJobs(): Promise<Job[]> {
  const data = await json<Job[] | { jobs?: Job[] }>("/api/jobs");
  return Array.isArray(data) ? data : Array.isArray(data.jobs) ? data.jobs : [];
}

export const getJob = (id: string) => json<Job>("/api/jobs/" + encodeURIComponent(id));
export const runJob = (request: JobRequest) => json<Job>("/api/jobs", post(request));
export const cancelJob = (id: string) => json<unknown>("/api/jobs/" + encodeURIComponent(id) + "/cancel", post({}));

export async function uploadFile(file: File): Promise<Upload> {
  const body = new FormData();
  body.append("file", file);
  return json<Upload>("/api/datasets", { method: "POST", body });
}

export function artifacts(data: unknown): Artifact[] {
  const rows = Array.isArray(data) ? data : Object.entries(record(data) || {}).map(([name, item]) =>
    record(item) ? { name, ...record(item) } : { name, path: item },
  );
  return rows.flatMap((entry): Artifact[] => {
    if (typeof entry === "string") return [{ name: entry.split(/[\\/]/).at(-1) || entry, path: entry }];
    const item = record(entry);
    if (!item) return [];
    const path = text(item.path ?? item.file ?? item.name);
    if (!path) return [];
    return [{
      name: text(item.name, path.split(/[\\/]/).at(-1) || path),
      path,
      size: typeof item.size === "number" ? item.size : typeof item.bytes === "number" ? item.bytes : undefined,
      sha256: typeof item.sha256 === "string" ? item.sha256 : undefined,
      media_type: typeof item.media_type === "string" ? item.media_type : undefined,
    }];
  });
}

export const artifactUrl = (id: string, path: string) =>
  "/api/jobs/" + encodeURIComponent(id) + "/artifacts/" + path.replaceAll("\\", "/").split("/").map(encodeURIComponent).join("/");

export const readArtifact = (id: string, path: string) => json<unknown>(artifactUrl(id, path));

export async function exportRun(id: string): Promise<{ message: string; url?: string; name?: string }> {
  const response = await fetch("/api/export/" + encodeURIComponent(id), post({}));
  const mime = response.headers.get("content-type") || "";
  if (mime.includes("json")) {
    const payload = await response.json();
    if (!response.ok) throw new Error(errorText(payload) || "Could not export this run.");
    const item = record(payload);
    const url = text(item?.download_url ?? item?.url);
    return { message: text(item?.path ?? item?.message, "Export saved."), url: url.startsWith("/") && !url.startsWith("//") ? url : undefined };
  }
  if (!response.ok) throw new Error("Could not export this run (" + response.status + ").");
  const blob = await response.blob();
  const name = /filename="?([^";]+)"?/i.exec(response.headers.get("content-disposition") || "")?.[1] || "renigma-run-" + id + ".zip";
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return { message: "Export downloaded.", name };
}
