import { useState } from "react";

// Grade/school aren't sent to the backend yet — no endpoint accepts them
// (src/api/schemas.py has no grade/school field) — this is client-only
// state, persisted so the choice survives a reload, same pattern as
// useChatThreads' THREAD_STORAGE_KEY. Wiring these into the tutor/chat
// request payloads is a separate backend change.
const SCHOOL_STORAGE_KEY = "tutorSchool";
const GRADE_STORAGE_KEY = "tutorGrade";

export type SchoolLevel = "elementary" | "middle" | "high";

export const SCHOOL_LEVEL_OPTIONS: { value: SchoolLevel; label: string }[] = [
  { value: "elementary", label: "Elementary School" },
  { value: "middle", label: "Middle School" },
  { value: "high", label: "High School" },
];

// Grades 1 through 13.
export const GRADE_OPTIONS: { value: string; label: string }[] = Array.from(
  { length: 13 },
  (_, i) => {
    const grade = String(i + 1);
    return { value: grade, label: `Grade ${grade}` };
  }
);

export function useTutorPreferences() {
  const [school, setSchoolState] = useState<SchoolLevel | null>(
    () => (localStorage.getItem(SCHOOL_STORAGE_KEY) as SchoolLevel | null) ?? null
  );
  const [grade, setGradeState] = useState<string | null>(() =>
    localStorage.getItem(GRADE_STORAGE_KEY)
  );

  function setSchool(value: SchoolLevel | null) {
    setSchoolState(value);
    if (value) localStorage.setItem(SCHOOL_STORAGE_KEY, value);
    else localStorage.removeItem(SCHOOL_STORAGE_KEY);
  }

  function setGrade(value: string | null) {
    setGradeState(value);
    if (value) localStorage.setItem(GRADE_STORAGE_KEY, value);
    else localStorage.removeItem(GRADE_STORAGE_KEY);
  }

  return { school, setSchool, grade, setGrade };
}
