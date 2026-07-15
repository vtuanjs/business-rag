import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { HttpError } from "../../../lib/http";
import { getAuthState, login } from "../../../lib/auth";

interface LoginFormValues {
  email: string;
  password: string;
}

export function useLoginForm() {
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();
  const location = useLocation();

  async function onFinish({ email, password }: LoginFormValues) {
    setSubmitting(true);
    setError(null);
    try {
      await login(email, password);
      // An admin always lands on / — never on whatever /admin/* page they
      // were bounced from before authenticating.
      if (getAuthState().user?.type === "ADMIN") {
        navigate("/", { replace: true });
        return;
      }
      const state = location.state as { from?: { pathname?: string } } | null;
      const dest = state?.from?.pathname || "/";
      navigate(dest, { replace: true });
    } catch (err) {
      setError(err instanceof HttpError ? err.message : "Couldn't sign in");
    } finally {
      setSubmitting(false);
    }
  }

  return { onFinish, submitting, error };
}
