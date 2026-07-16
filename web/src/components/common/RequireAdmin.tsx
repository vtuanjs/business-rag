import type { ReactNode } from "react";
import { Navigate } from "react-router-dom";
import { useAuth } from "../../hooks/useAuth";

// Route guard for /admin — layered inside RequireAuth (which handles the
// loading/unauthenticated states), so here we only reject an authenticated
// non-admin, sending them back to the chat page rather than the login page.
export default function RequireAdmin({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  if (user?.type !== "ADMIN") return <Navigate to="/" replace />;
  return children;
}
