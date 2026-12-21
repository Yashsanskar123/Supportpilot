import { Navigate, Route, Routes } from "react-router-dom";
import { RequireAuth } from "./hooks/auth";
import AdminLayout from "./layouts/AdminLayout";
import AssistantPage from "./pages/AssistantPage";
import ChatPage from "./pages/ChatPage";
import ConversationsPage from "./pages/ConversationsPage";
import AccountPage from "./pages/AccountPage";
import EvaluationPage from "./pages/EvaluationPage";
import TeamPage from "./pages/TeamPage";
import KnowledgeBasePage from "./pages/KnowledgeBasePage";
import LoginPage from "./pages/LoginPage";
import OverviewPage from "./pages/OverviewPage";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<ChatPage />} />
      <Route path="/login" element={<LoginPage />} />
      <Route
        path="/admin"
        element={
          <RequireAuth>
            <AdminLayout />
          </RequireAuth>
        }
      >
        <Route index element={<OverviewPage />} />
        <Route path="conversations" element={<ConversationsPage />} />
        <Route path="conversations/:id" element={<ConversationsPage />} />
        <Route path="knowledge-base" element={<KnowledgeBasePage />} />
        <Route path="assistant" element={<AssistantPage />} />
        <Route path="evaluation" element={<EvaluationPage />} />
        <Route path="team" element={<TeamPage />} />
        <Route path="account" element={<AccountPage />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
