import type { ReactNode } from "react";
import { Flex, Spin } from "antd";
import { Navigate } from "react-router-dom";
import { useAuth } from "../../hooks/useAuth";

// Route guard for /login — send an already-authenticated user (User or Admin)
// straight to / instead of letting them land back on the login form.
export default function RedirectIfAuthed({ children }: { children: ReactNode }) {
  const { status } = useAuth();

  if (status === "loading") {
    return (
      <Flex align="center" justify="center" style={{ minHeight: "100vh" }}>
        <Spin size="large" />
      </Flex>
    );
  }

  if (status === "authenticated") {
    return <Navigate to="/" replace />;
  }

  return children;
}
