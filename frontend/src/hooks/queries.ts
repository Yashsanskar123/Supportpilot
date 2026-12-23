import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../services/api";
import type {
  AssistantSettings,
  ChunkPreview,
  ConversationDetail,
  ConversationSummary,
  DocumentDetail,
  DocumentItem,
  EvalDataset,
  EvalRunDetail,
  EvalRunSummary,
  Escalation,
  Insights,
  Me,
  Message,
  Overview,
  TeamMember,
  Page,
  SearchResult,
} from "../types/api";

export const useOverview = () => useQuery({ queryKey: ["overview"], queryFn: () => api.get<Overview>("/api/overview"), refetchInterval: 15000 });

export const useInsights = (days = 30) =>
  useQuery({ queryKey: ["insights", days], queryFn: () => api.get<Insights>(`/api/overview/insights?days=${days}`), refetchInterval: 30000 });

// ---- documents (poll while anything is still being indexed)
export const useDocuments = (q: string, status: string) =>
  useQuery({
    queryKey: ["documents", q, status],
    queryFn: () => api.get<DocumentItem[]>(`/api/documents?${new URLSearchParams({ ...(q && { q }), ...(status && { status }) })}`),
    refetchInterval: (query) => (query.state.data?.some((d) => d.status === "uploaded" || d.status === "processing") ? 1500 : false),
  });
export const useDocument = (id: string | null) =>
  useQuery({ queryKey: ["document", id], queryFn: () => api.get<DocumentDetail>(`/api/documents/${id}`), enabled: !!id });
export const useDocumentChunks = (id: string | null) =>
  useQuery({ queryKey: ["document-chunks", id], queryFn: () => api.get<ChunkPreview[]>(`/api/documents/${id}/chunks?limit=50`), enabled: !!id });
export const useUploadDocument = () => {
  const qc = useQueryClient();
  return useMutation({ mutationFn: (file: File) => api.upload<DocumentItem>("/api/documents", file), onSettled: () => qc.invalidateQueries({ queryKey: ["documents"] }) });
};
export const useDeleteDocument = () => {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.del(`/api/documents/${id}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["documents"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });
};
export const useReindex = () => {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.post<DocumentDetail>(`/api/documents/${id}/reindex`),
    onSuccess: (_d, id) => {
      qc.invalidateQueries({ queryKey: ["documents"] });
      qc.invalidateQueries({ queryKey: ["document", id] });
    },
  });
};
export const useKbSearch = () => useMutation({ mutationFn: (query: string) => api.post<SearchResult>("/api/knowledge-base/search", { query }) });

// ---- conversations
export interface ConversationFilters {
  q: string;
  status: string;
  unanswered: boolean;
}
export const useConversations = (f: ConversationFilters) =>
  useQuery({
    queryKey: ["conversations", f],
    queryFn: () => {
      const p = new URLSearchParams({ limit: "100" });
      if (f.q) p.set("q", f.q);
      if (f.status) p.set("status", f.status);
      if (f.unanswered) p.set("unanswered", "true");
      return api.get<Page<ConversationSummary>>(`/api/conversations?${p}`);
    },
    placeholderData: keepPreviousData,
    refetchInterval: 10000,
  });
export const useConversation = (id: string | null) =>
  useQuery({ queryKey: ["conversation", id], queryFn: () => api.get<ConversationDetail>(`/api/conversations/${id}`), enabled: !!id, refetchInterval: 8000 });

function useInvalidateConversation() {
  const qc = useQueryClient();
  return (id: string) => {
    qc.invalidateQueries({ queryKey: ["conversation", id] });
    qc.invalidateQueries({ queryKey: ["conversations"] });
    qc.invalidateQueries({ queryKey: ["overview"] });
  };
}
export const useAgentReply = (conversationId: string) => {
  const done = useInvalidateConversation();
  return useMutation({
    mutationFn: (content: string) => api.post<Message>(`/api/conversations/${conversationId}/reply`, { content }),
    onSuccess: () => done(conversationId),
  });
};
export const useResolveConversation = (conversationId: string) => {
  const done = useInvalidateConversation();
  return useMutation({
    mutationFn: (note: string) => api.post<ConversationDetail>(`/api/conversations/${conversationId}/resolve`, { note: note || null }),
    onSuccess: () => done(conversationId),
  });
};
export const useStartReview = (conversationId: string) => {
  const done = useInvalidateConversation();
  return useMutation({
    mutationFn: (escalationId: string) => api.post<Escalation>(`/api/escalations/${escalationId}/review`),
    onSuccess: () => done(conversationId),
  });
};

// ---- settings & evaluation
export const useSettings = () => useQuery({ queryKey: ["settings"], queryFn: () => api.get<AssistantSettings>("/api/settings") });
export const useSaveSettings = () => {
  const qc = useQueryClient();
  return useMutation({ mutationFn: (s: AssistantSettings) => api.put<AssistantSettings>("/api/settings", s), onSuccess: (data) => qc.setQueryData(["settings"], data) });
};
export const useEvalDatasets = () => useQuery({ queryKey: ["eval-datasets"], queryFn: () => api.get<EvalDataset[]>("/api/evaluation/datasets") });
export const useEvalRuns = () =>
  useQuery({
    queryKey: ["eval-runs"],
    queryFn: () => api.get<EvalRunSummary[]>("/api/evaluation/runs"),
    refetchInterval: (q) => (q.state.data?.some((r) => r.status === "running") ? 2000 : false),
  });
export const useEvalRun = (id: string | null) =>
  useQuery({ queryKey: ["eval-run", id], queryFn: () => api.get<EvalRunDetail>(`/api/evaluation/runs/${id}`), enabled: !!id, refetchInterval: (q) => (q.state.data?.status === "running" ? 2000 : false) });
export const useStartEval = () => {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (v: { dataset: string; with_generation: boolean; judge: boolean }) => api.post<EvalRunSummary>("/api/evaluation/runs", v),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["eval-runs"] }),
  });
};
export const useContinueEval = () => {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.post<EvalRunSummary>(`/api/evaluation/runs/${id}/continue`),
    onSuccess: (_run, id) => {
      qc.invalidateQueries({ queryKey: ["eval-runs"] });
      qc.invalidateQueries({ queryKey: ["eval-run", id] });
    },
  });
};
export const useCancelEval = () => {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.post<EvalRunSummary>(`/api/evaluation/runs/${id}/cancel`),
    onSuccess: (_run, id) => {
      qc.invalidateQueries({ queryKey: ["eval-runs"] });
      qc.invalidateQueries({ queryKey: ["eval-run", id] });
    },
  });
};
export const useSeedDataset = () => {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (name: string) => api.post<{ added: string[] }>(`/api/evaluation/datasets/${name}/seed`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["eval-datasets"] });
      qc.invalidateQueries({ queryKey: ["documents"] });
    },
  });
};

// ---- account and team
// Keyed by email: signing out and in as someone else must never reuse the previous person's answer.
export const useMe = (email: string | null) => useQuery({ queryKey: ["me", email], queryFn: () => api.get<Me>("/api/auth/me"), retry: false, staleTime: 60_000 });
export const useTeam = () => useQuery({ queryKey: ["team"], queryFn: () => api.get<TeamMember[]>("/api/users") });
export const useAddMember = () => {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: { email: string; password: string }) => api.post<TeamMember>("/api/users", body),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["team"] }),
  });
};
export const useMemberAction = () => {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, action, password }: { id: string; action: "deactivate" | "reactivate" | "reset-password"; password?: string }) =>
      api.post<TeamMember>(`/api/users/${id}/${action}`, action === "reset-password" ? { password } : undefined),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["team"] }),
  });
};
