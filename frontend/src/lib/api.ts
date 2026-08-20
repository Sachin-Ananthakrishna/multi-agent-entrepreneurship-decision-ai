import type { BusinessAssessmentRequest, BusinessAssessmentResponse } from "@/types/api";

const API_BASE = import.meta.env.VITE_API_BASE ?? "/api";

async function requestResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function analyzeBusiness(
  payload: BusinessAssessmentRequest
): Promise<BusinessAssessmentResponse> {
  const response = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return requestResponse<BusinessAssessmentResponse>(response);
}

export async function fetchCities(): Promise<string[]> {
  const response = await fetch(`${API_BASE}/options/cities`);
  return requestResponse<string[]>(response);
}

export async function fetchCuisines(): Promise<string[]> {
  const response = await fetch(`${API_BASE}/options/cuisines`);
  return requestResponse<string[]>(response);
}