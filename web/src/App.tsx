import { useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import RequireAuth from "./components/common/RequireAuth";
import RequireAdmin from "./components/common/RequireAdmin";
import RedirectIfAuthed from "./components/common/RedirectIfAuthed";
import LoginPage from "./app/login/page";
import TutorPage from "./app/tutor/page";
import AdminLayout from "./app/admin/_ui/AdminLayout";
import DashboardTab from "./app/admin/_ui/DashboardTab";
import SpansTab from "./app/admin/_ui/SpansTab";
import SessionsTab from "./app/admin/_ui/SessionsTab";
import EvaluateTab from "./app/admin/_ui/EvaluateTab";
import EvalRunsTab from "./app/admin/_ui/EvalRunsTab";
import DatasetsTab from "./app/admin/_ui/DatasetsTab";
import CriteriaTab from "./app/admin/_ui/CriteriaTab";
import EscalationsTab from "./app/admin/_ui/EscalationsTab";
import PromptsTab from "./app/admin/_ui/PromptsTab";
import FewShotExamplesTab from "./app/admin/_ui/FewShotExamplesTab";
import ToolsTab from "./app/admin/_ui/ToolsTab";
import ToolDomainsTab from "./app/admin/_ui/ToolDomainsTab";
import CircuitBreakersTab from "./app/admin/_ui/CircuitBreakersTab";
import KvCacheTab from "./app/admin/_ui/KvCacheTab";
import SemanticCacheTab from "./app/admin/_ui/SemanticCacheTab";
import EscalationDetailPage from "./app/admin/escalations/detail/page";
import ThreadDetailPage from "./app/admin/sessions/thread/page";
import DatasetDetailPage from "./app/admin/datasets/detail/page";
import { initAuth } from "./lib/auth";

export default function App() {
  useEffect(() => {
    initAuth();
  }, []);

  return (
    <BrowserRouter>
      <Routes>
        <Route
          path="/login"
          element={
            <RedirectIfAuthed>
              <LoginPage />
            </RedirectIfAuthed>
          }
        />
        <Route
          path="/admin"
          element={
            <RequireAuth>
              <RequireAdmin>
                <AdminLayout />
              </RequireAdmin>
            </RequireAuth>
          }
        >
          <Route index element={<Navigate to="dashboard" replace />} />
          <Route path="dashboard" element={<DashboardTab />} />
          <Route path="spans" element={<SpansTab />} />
          <Route path="thread" element={<SessionsTab />} />
          <Route path="thread/:threadId" element={<ThreadDetailPage />} />
          <Route path="evaluate" element={<EvaluateTab />} />
          <Route path="evals/runs" element={<EvalRunsTab />} />
          <Route path="datasets" element={<DatasetsTab />} />
          <Route path="datasets/:suiteId" element={<DatasetDetailPage />} />
          <Route path="criteria" element={<CriteriaTab />} />
          <Route path="escalations" element={<EscalationsTab />} />
          <Route path="escalations/:id" element={<EscalationDetailPage />} />
          <Route path="prompts" element={<PromptsTab />} />
          <Route path="few-shot-examples" element={<FewShotExamplesTab />} />
          <Route path="tools" element={<ToolsTab />} />
          <Route path="tool-domains" element={<ToolDomainsTab />} />
          <Route path="ai-gateway/circuit-breakers" element={<CircuitBreakersTab />} />
          <Route path="ai-gateway/kv-cache" element={<KvCacheTab />} />
          <Route path="ai-gateway/semantic-cache" element={<SemanticCacheTab />} />
        </Route>
        <Route
          path="/*"
          element={
            <RequireAuth>
              <TutorPage />
            </RequireAuth>
          }
        />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
