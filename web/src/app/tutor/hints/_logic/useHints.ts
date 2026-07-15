import { useState } from "react";
import { postJSON } from "../../../../lib/api";
import type { Hints } from "../../../../lib/types";

interface SubmitArgs {
  question: string;
  student_attempt?: string | null;
  image_path?: string | null;
}

interface HintsResponse {
  hints: Hints;
}

export function useHints(grade?: string | null, school?: string | null) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hints, setHints] = useState<Hints | null>(null);

  async function submit({ question, student_attempt, image_path }: SubmitArgs) {
    setLoading(true);
    setError(null);
    setHints(null);
    try {
      const data = await postJSON<HintsResponse>("/tutor/hints", {
        question,
        student_attempt: student_attempt || null,
        image_path: image_path || null,
        grade: grade || null,
        school: school || null,
      });
      setHints(data.hints);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  return { submit, loading, error, hints };
}
