export class ApiError extends Error {
  constructor(code, message, status = 0, details = null) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

async function requestJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, {
      ...options,
      headers: { Accept: "application/json", ...options.headers },
    });
  } catch (error) {
    throw new ApiError("NETWORK_ERROR", "网络连接失败，请重试", 0, {
      cause: error?.name,
    });
  }
  if (response.status === 204) return null;
  const isJson = response.headers
    .get("content-type")
    ?.includes("application/json");
  const body = isJson ? await response.json() : null;
  if (!response.ok) {
    const problem = body?.error;
    throw new ApiError(
      problem?.code || "HTTP_ERROR",
      problem?.message || "请求失败，请重试",
      response.status,
      problem?.details,
    );
  }
  return body;
}

export function createScan(file) {
  const form = new FormData();
  form.append("file", file, file.name);
  return requestJson("/api/scans", { method: "POST", body: form });
}

export function processScan(taskId, corners) {
  return requestJson(`/api/scans/${taskId}/process`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ corners }),
  });
}

export async function deleteScan(taskId) {
  try {
    return await requestJson(`/api/scans/${taskId}`, { method: "DELETE" });
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return null;
    throw error;
  }
}
