import { useState } from "react";
import { postJSON } from "../../../../lib/api";
import type { Solution } from "../../../../lib/types";

interface SubmitArgs {
  question: string;
  image_path?: string | null;
}

export function useSolution(grade?: string | null, school?: string | null) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [solution, setSolution] = useState<Solution | null>(null);

  async function submit({ question, image_path }: SubmitArgs) {
    setLoading(true);
    setError(null);
    setSolution(null);
    try {
      setSolution(
        await postJSON<Solution>("/tutor/solution", {
          question,
          image_path: image_path || null,
          grade: grade || null,
          school: school || null,
        })
      );
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  return { submit, loading, error, solution };
}
