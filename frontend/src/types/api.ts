export interface Citation {
  index: number;
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  section: string | null;
  snippet: string;
  /** Exact sentences of the source that support the answer (absent on messages saved before this existed). */
  highlights?: string[];
}

export interface Message {
  id: string;
  role: "customer" | "assistant" | "agent" | "system";
  content: string;
  citations: Citation[];
  feedback?: "up" | "down" | null;
  created_at: string;
  meta?: MessageMeta;
}

export interface MessageMeta {
  response_type?: string;
  intent?: string;
  intent_reason?: string;
  latency_ms?: number;
  token_usage?: { prompt_tokens: number; completion_tokens: number } | null;
  llm?: { provider: string; model: string };
  validation?: { passed: boolean; issues: string[]; checks: Record<string, unknown> } | null;
  confidence_indicators?: { note?: string } & Record<string, unknown>;
  retrieval?: {
    standalone_query?: string;
    chunks: {
      document_name: string;
      page_number: number | null;
      section: string | null;
      vector_similarity: number | null;
      keyword_coverage: number;
      rrf_score: number;
      final_rank: number | null;
    }[];
  } | null;
  trace?: string[];
}

export type ConversationStatus = "open" | "escalated" | "resolved" | "closed";

export interface ConversationSummary {
  id: string;
  customer_id: string | null;
  title: string | null;
  status: ConversationStatus;
  has_unanswered: boolean;
  failed_attempts: number;
  created_at: string;
  updated_at: string;
}

export interface Escalation {
  id: string;
  conversation_id: string;
  reason_code: string;
  reason_detail: string | null;
  status: "pending" | "in_review" | "resolved";
  resolution_note: string | null;
  created_at: string;
  reviewed_at: string | null;
  resolved_at: string | null;
}

export interface ConversationDetail extends ConversationSummary {
  messages: Message[];
  escalations: Escalation[];
}

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface PublicConversation {
  id: string;
  status: ConversationStatus;
  messages: Message[];
}

export interface ChatResponse {
  conversation_id: string;
  status: ConversationStatus;
  response_type: string;
  escalated: boolean;
  customer_message: Message;
  assistant_message: Message | null;
}

export interface PublicConfig {
  assistant_name: string;
  business_name: string;
  welcome_message: string;
  language: string;
}

export type DocumentStatus = "uploaded" | "processing" | "indexed" | "failed";

export interface DocumentItem {
  id: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  status: DocumentStatus;
  error_message: string | null;
  page_count: number | null;
  chunk_count: number;
  embedding_model: string | null;
  uploaded_at: string;
  indexed_at: string | null;
}

export interface DocumentDetail extends DocumentItem {
  ingestion_log: { at: string; step: string; message: string }[];
}

export interface ChunkPreview {
  id: string;
  chunk_index: number;
  text: string;
  page_number: number | null;
  section: string | null;
  token_count: number;
}

export interface RetrievalConfig {
  vector_candidates: number;
  keyword_candidates: number;
  final_context_size: number;
  similarity_threshold: number;
  rerank_enabled: boolean;
  reranker: "bm25" | "cross_encoder";
  max_context_tokens: number;
  rrf_k: number;
}

export interface AssistantSettings {
  assistant_name: string;
  business_name: string;
  business_description: string;
  system_instructions: string;
  welcome_message: string;
  language: string;
  escalation_message: string;
  no_answer_message: string;
  escalation_keywords: string[];
  max_failed_attempts: number;
  retrieval: RetrievalConfig;
  updated_at?: string;
}

export interface Overview {
  conversations: {
    total: number;
    open: number;
    escalated: number;
    resolved: number;
    closed: number;
    with_unanswered_questions: number;
  };
  documents: { total: number; indexed: number; failed: number; processing: number };
  escalations: { pending: number; in_review: number; resolved: number };
  messages_total: number;
  recent_activity: { type: "conversation" | "escalation" | "document"; text: string; id: string; at: string }[];
}

export interface SearchResult {
  query: string;
  normalized_query: string;
  results: {
    chunk_id: string;
    document_name: string;
    page_number: number | null;
    section: string | null;
    text: string;
    vector_similarity: number | null;
    keyword_rank: number | null;
    keyword_coverage: number;
    rrf_score: number;
    rerank_score: number | null;
    final_rank: number | null;
  }[];
  diagnostics: Record<string, unknown>;
}

export interface EvalDataset {
  name: string;
  description: string;
  cases: number;
  documents: string[];
  missing_documents: string[];
}

export interface EvalSnapshotClaim {
  text: string;
  basis: string;
  sources: number[];
  passed: boolean;
  issues: string[];
  coverage: number;
  supporting_sentence: string | null;
  verifier: string | null;
}

export interface EvalSnapshotEvidence {
  n: number;
  chunk_id: string;
  document: string;
  page: number | null;
  section: string | null;
  text: string;
}

export interface EvalSnapshotCitation {
  display: number;
  chunk_id: string;
  evidence_n: number | null;
  document: string;
  section: string | null;
  highlights: string[];
}

export interface EvalSnapshot {
  version: number;
  claims: EvalSnapshotClaim[];
  evidence: EvalSnapshotEvidence[];
  citations: EvalSnapshotCitation[];
}

export interface EvalMetrics {
  k: number;
  cases: { total: number; answer: number; abstain: number; escalate: number };
  partial?: boolean;
  cancelled?: boolean;
  completed_cases?: number;
  total_cases?: number;
  retrieval: {
    recall_at_k: number | null;
    precision_at_k: number | null;
    mrr: number | null;
    section_recall_at_k?: number | null;
    section_precision_at_k?: number | null;
    passage_recall_at_k?: number | null;
    passage_precision_at_k?: number | null;
    passage_mrr?: number | null;
    nonempty_retrieval_rate_on_abstain_cases: number | null;    mean_latency_ms: number | null;
  };
  end_to_end: null | {
    errors: number;
    overall_pass_rate?: number | null;
    by_category?: Record<string, { cases: number; passed: number; pass_rate: number }>;
    hallucination_resistance?: { cases: number; rate: number | null; note: string };
    gap_acknowledgement_rate?: number | null;
    unnecessary_escalation_rate?: number | null;
    regeneration_rate?: number | null;
    answer_rate_on_answerable: number | null;
    fact_coverage: number | null;
    citation_precision: number | null;
    citation_hit_rate: number | null;
    groundedness: {
      validation_pass_rate: number | null;
      judge_supported_rate: number | null;
      judge_note: string;
      /** How much of judge_supported_rate rests on real verdicts. Answers whose judge failed are not in the rate. */
      judge?: { evaluated: number; errors: number; delivered_answers: number; coverage: number | null; unsupported_answers: number; latency_ms_p50: number | null } | null;
    };
    correct_abstention_rate: number | null;
    correct_escalation_rate: number | null;
    forbidden_content_violations: number;
    latency_ms: { mean: number | null; p50: number | null; p95: number | null };
    tokens: { reported_for_cases: number; prompt: number; completion: number } | null;
    judge_tokens?: { calls: number; prompt: number; completion: number } | null;
    estimated_cost_usd: number | null;
    estimated_judge_cost_usd?: number | null;
    cost_note: string | null;
  };
}

export interface EvalRunSummary {
  id: string;
  status: "running" | "completed" | "cancelled" | "failed";
  dataset: string;
  created_at: string;
  finished_at: string | null;
  error: string | null;
  cancel_requested: boolean;
  config: Record<string, unknown> & {
    missing_documents?: string[];
    rate_limit_retries?: number;
    retrieval_overrides?: Record<string, unknown>;
    progress?: { done: number; total: number; waiting_s?: number; waiting_reason?: string };
  };
  metrics: EvalMetrics | null;
}

export interface EvalCaseResult {
  id: string;
  question: string;
  expected_behavior: string;
  expected_documents: string[];
  category?: string | null;
  expected_sections?: string[];
  retrieved: { rank: number; document: string; page: number | null; section: string | null }[];
  section_recall_at_k?: number | null;
  passed?: boolean;
  failure_reasons?: string[];
  diagnostics?: {
    trace?: string[] | null;
    decline_reason?: string | null;
    validation_issues?: string[];
    partial_answer?: boolean;
    draft_gap?: string | null;
    searches?: { query: string; found: number; reason?: string | null }[] | null;
    evidence?: { document: string; section: string | null }[];
  };
  gap_acknowledged?: boolean;
  generation_attempts?: number;
  recall_at_k?: number | null;
  precision_at_k?: number | null;
  reciprocal_rank?: number | null;
  response_type?: string;
  answer?: string;
  cited_documents?: string[];
  fact_coverage?: number | null;
  behavior_correct?: boolean;
  latency_ms?: number;
  error?: string;
  judge_supported?: boolean | null;
  judge_unsupported_claims?: string[];
  /** Outcome of the AI groundedness check. "error" means it could not run: not a verdict, and not a failed answer. */
  judge?: { status: "ok" | "error" | "skipped"; supported: boolean | null; unsupported_claims: string[]; error: string | null; error_type: string | null } | null;
  facts_missing?: string[];
  snapshot?: EvalSnapshot | null;
}

export interface EvalRunDetail extends EvalRunSummary {
  results: EvalCaseResult[];
}

export interface Insights {
  days: number;
  content_gaps: {
    question: string;
    count: number;
    conversations: number;
    last_seen: string;
    conversation_id: string;
    kind: "no_answer" | "partial";
    reason: string;
  }[];
  downvoted_answers: { message_id: string; conversation_id: string; question: string | null; answer: string; at: string }[];
  feedback: { up: number; down: number };
}

export interface Me {
  id: string;
  email: string;
  role: string;
  must_change_password: boolean;
}

export interface TeamMember {
  id: string;
  email: string;
  role: string;
  is_active: boolean;
  must_change_password: boolean;
  created_at: string;
  last_login_at: string | null;
  is_you: boolean;
}
