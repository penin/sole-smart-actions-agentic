import { pct } from "../lib/format";
import type { AgentTrace, RetrieverDiagnostics, SupportResolution, TraceBuckets, TraceSupport } from "../types";

function Row({ label, children, testid }: { label: string; children: React.ReactNode; testid?: string }) {
  return (
    <div className="grid grid-cols-[8.5rem_1fr] gap-2 border-b border-slate-100 py-1.5 text-xs">
      <dt className="text-slate-500">{label}</dt>
      <dd className="min-w-0 break-words text-navy-900" data-testid={testid}>
        {children}
      </dd>
    </div>
  );
}

const SOURCE_LABEL: Record<string, string> = {
  native: "Native structured response",
  local_parse: "Recovered locally (text/JSON tool call parsed and validated)",
  deterministic_from_tool_results: "Recovered locally (built from this turn's tool results)",
  llm_recovery: "Recovered with an additional LLM call",
  plain_text_reply: "Plain-text reply (accepted after cleaning)",
  unrecoverable: "Unrecoverable: customer-friendly error shown",
  provider_error: "Provider error: customer-friendly error shown",
};

const n = (v: number | null | undefined) => (v === null || v === undefined ? "unavailable" : v.toLocaleString());
const LANG_NAME: Record<string, string> = { en: "English", fj: "iTaukei (Fijian)", mixed: "Mixed iTaukei-English", uncertain: "Uncertain" };
const str = (v: unknown) => (v === null || v === undefined || v === "" ? "–" : String(v));

function cost(c: { amount: number | null; currency: string; status: string }) {
  if (c.status === "no_llm_calls") return "0 (no LLM call)";
  if (c.status === "not_applicable") return "not applicable (mock provider)";
  if (c.amount === null) return "unavailable (no verified pricing)";
  return `${c.currency} ${c.amount.toFixed(6)} (estimate)`;
}

export function TechnicalPanel({ trace }: { trace: AgentTrace | null }) {
  if (!trace) {
    return (
      <section className="card p-5 text-xs text-slate-500" data-testid="tech-panel">
        <h2 className="card-title text-base">Technical Details</h2>
        <p className="mt-2">Send a message to see how it was routed and executed.</p>
      </section>
    );
  }
  const t = trace.totals;
  const u = t.usage;
  const lg = trace.language as Record<string, unknown>;
  const sw = (lg.switch ?? {}) as { detected?: boolean; applied?: boolean };
  const ent = trace.entities;
  const loc = trace.localization;
  return (
    <section aria-labelledby="tech-title" className="card p-5" data-testid="tech-panel">
      <h2 id="tech-title" className="card-title text-base">
        Technical Details
      </h2>
      <p className="mt-0.5 text-[11px] text-slate-500">Observable steps and decision summaries only (no hidden model reasoning).</p>
      <dl className="mt-3">
        <Row label="Input" testid="tech-input">
          “{trace.original_input}”
          {trace.input?.method === "voice" ? (
            <span className="block text-[11px] text-slate-600">
              <span className="font-semibold">voice</span> · {trace.input.asr_provider} / {trace.input.asr_model} ({trace.input.asr_device}) ·
              {trace.input.compute_type ? ` ${trace.input.compute_type} ·` : ""} language {trace.input.language_mode ?? "–"}
              {trace.input.detected_language ? ` (detected ${trace.input.detected_language}${trace.input.language_probability != null ? `, p=${trace.input.language_probability}` : ""})` : ""}
              {" · "}contextual prompt {trace.input.prompt_used ? "on (customer's contact names)" : "off"}
              {trace.input.quiet_audio ? " · very quiet recording" : ""}
              <span className="block text-slate-500">
                model scores (not calibrated confidence): avg log-prob {trace.input.avg_logprob ?? "–"} · no-speech prob {trace.input.no_speech_prob ?? "–"}
              </span>
              <span className="block">
                raw transcript “{trace.input.raw_transcript}” · {trace.input.edited ? "edited by the customer before sending" : "sent as transcribed"}
              </span>
              <span className="block">
                audio {trace.input.audio_duration_s ?? "–"} s, {trace.input.audio_format ?? "–"}
                {trace.input.timings_ms &&
                  ` · capture ${trace.input.timings_ms.capture} ms · upload/network ${trace.input.timings_ms.upload_and_network} ms · preprocessing ${trace.input.timings_ms.preprocess} ms · ASR inference ${trace.input.timings_ms.inference} ms · transcription total ${trace.input.timings_ms.transcription_total} ms`}
                {trace.input.real_time_factor != null && ` · real-time factor ${trace.input.real_time_factor}`}
              </span>
              <span className="block text-slate-400">self-hosted inference: no per-request API charge, but it uses server CPU/GPU (not free infrastructure)</span>
            </span>
          ) : (
            <span className="block text-[11px] text-slate-500">typed</span>
          )}
        </Row>
        <Row label="Language" testid="tech-language">
          <span className="font-semibold">{LANG_NAME[str(lg.detected_language)] ?? str(lg.detected_language)}</span>
          {lg.certainty ? ` · ${str(lg.certainty)} certainty (${str(lg.evidence_count)} evidence words; rule-based, no probability)` : ""}
          <span className="block">
            route {str(lg.route)} · input {str(lg.input_language)} ({str(lg.source)}) · reply{" "}
            <span className="font-semibold">{str(lg.response_language)}</span>
            {sw.applied ? " · language switch applied" : sw.detected ? " · short reply: conversation language kept" : ""}
            {lg.follow_up ? " · follow-up read with conversation state" : ""}
          </span>
          <span className="block text-[11px] text-slate-500">{str(lg.evidence)}</span>
        </Row>
        <Row label="Classifier" testid="tech-classifier">
          {trace.classifier ? (
            <>
              {trace.classifier.model}: <span className="font-mono">{trace.classifier.intent}</span> {pct(trace.classifier.confidence)} (
              {trace.classifier.confidence_type}) · {trace.classifier.routing_action}
              <span className="block text-[11px] text-slate-500">advisory hint for the agent (selected for the detected language)</span>
              <span className="block text-[11px] text-slate-500">
                alternatives: {trace.classifier.top_predictions.slice(1).map((p) => `${p.intent} ${pct(p.confidence)}`).join(", ")}
              </span>
            </>
          ) : (
            "not run (LLM_ONLY)"
          )}
        </Row>
        {ent && (
          <Row label="Entities" testid="tech-entities">
            <span className="block">
              amount{" "}
              {ent.amount.status === "unique" ? (
                <>
                  <span className="font-semibold">{ent.amount.value}</span> (customer wrote “{ent.amount.source_text}”)
                </>
              ) : (
                `${ent.amount.status}${ent.amount.candidates?.length ? `: ${ent.amount.candidates.join(" / ")}` : ""}`
              )}
            </span>
            <span className="block">
              recipient {str(ent.recipient)} · biller {str(ent.biller ?? ent.bill_category)} · type {str(ent.transaction_type)}
              {ent.transaction_count ? ` · count ${ent.transaction_count}` : ""}
              {ent.remaining_balance ? ` · keep ${ent.remaining_balance}` : ""}
              {ent.date_range ? ` · ${ent.date_range.label} (${ent.date_range.start_date}…${ent.date_range.end_date})` : ""}
            </span>
            <span className="block text-[11px] text-slate-500">
              deterministic parser (no LLM) · number normalisation {loc?.normalization_used ? "used (spelled-out words)" : "not needed"} · validated by the
              backend before any draft
            </span>
          </Row>
        )}
        {loc && (
          <Row label="Reply language" testid="tech-localization">
            {str(loc.response_language)} ·{" "}
            {loc.deterministic_template ? (
              <>
                template <span className="font-mono">{loc.template_key}</span> (backend values)
              </>
            ) : loc.llm_generated_text ? (
              "model-written text"
            ) : (
              "–"
            )}
            {loc.reply_language_detected ? ` · reply looks ${loc.reply_language_detected}` : ""}
            {loc.template_review && loc.template_review !== "reviewed" && (
              <span className="block text-[11px] text-amber-700">iTaukei templates: {loc.template_review.replace(/_/g, " ").toLowerCase()}</span>
            )}
            <span className="block text-[11px] text-slate-500">translation layer: none (deterministic normalisation and templates)</span>
          </Row>
        )}
        {trace.support && <SupportRows s={trace.support} />}
        {trace.buckets && <BucketRows b={trace.buckets} />}
        <Row label="Mode / path" testid="tech-path">
          {trace.mode} → <span className="font-semibold">{trace.path}</span>
          <span className="block text-[11px] text-slate-500">{trace.routing_reason}</span>
        </Row>
        {trace.fast_path?.reason && (
          <Row label="Fast path">
            {trace.fast_path.eligible ? "eligible" : "not eligible"} · {trace.fast_path.reason}
          </Row>
        )}
        <Row label="LLM invoked" testid="tech-llm">
          {trace.llm_invoked ? `yes · ${t.llm_calls} call(s), ${trace.iterations} iteration(s)` : "no · 0 calls"}
          {trace.provider && (
            <span className="block text-[11px] text-slate-500">
              {trace.provider.error ? `provider error: ${trace.provider.error}` : `${trace.provider.provider} / ${trace.provider.model}${trace.provider.mock ? " (mock, not an LLM)" : ""}`}
            </span>
          )}
        </Row>
        <Row label="Tool calls" testid="tech-tools">
          {trace.tool_calls.length === 0 ? (
            "none"
          ) : (
            <ol className="list-decimal space-y-1 pl-4">
              {trace.tool_calls.map((c, i) => (
                <li key={i}>
                  <span className="font-mono font-semibold">{c.tool}</span>
                  {c.duplicate ? " (reused)" : ""} {c.ok ? "✓" : `✗ ${c.error}`}
                  <span className="block font-mono text-[10px] break-all text-slate-500">args {JSON.stringify(c.arguments)}</span>
                  <span className="block font-mono text-[10px] break-all text-slate-500">
                    result {JSON.stringify(c.result).slice(0, 220)}
                  </span>
                </li>
              ))}
            </ol>
          )}
        </Row>
        <Row label="Response type">
          {trace.final_response_type}
          {trace.response_handling?.navigation && <span className="block text-[11px] text-slate-500">UI action: {trace.response_handling.navigation}</span>}
        </Row>
        {trace.response_handling && trace.response_handling.outputs.length > 0 && (
          <Row label="Response handling" testid="tech-response">
            <span className="font-semibold">{SOURCE_LABEL[trace.response_handling.final_source ?? ""] ?? trace.response_handling.final_source}</span>
            <ol className="mt-1 list-decimal pl-4 text-[11px]">
              {trace.response_handling.outputs.map((o) => (
                <li key={o.call}>
                  call {o.call} ({o.purpose}): <span className={o.native ? "text-teal-700" : "text-amber-700"}>{o.format}</span>
                  {o.tools.length > 0 ? ` → ${o.tools.join(", ")}` : ""}
                  {o.error ? ` · ${o.error}` : ""}
                </li>
              ))}
            </ol>
            <span className="block text-[11px] text-slate-500">
              native tool calling {trace.response_handling.all_outputs_native ? "throughout" : trace.response_handling.native_tool_calling_used ? "partly" : "not used"} ·
              normalisation {trace.response_handling.normalization_required ? "required" : "not required"} · compatibility parsing{" "}
              {trace.response_handling.compatibility_parsing ? "yes" : "no"} · regeneration {trace.response_handling.regeneration ? "yes" : "no"} · recovery attempts{" "}
              {trace.response_handling.recovery_attempts} · outcome {trace.response_handling.recovery_outcome}
              {trace.response_handling.upgraded_to_navigation ? " · upgraded to confirmation (draft prepared this turn)" : ""}
              {trace.response_handling.exposure_cleaned.length > 0 ? ` · cleaned from customer text: ${trace.response_handling.exposure_cleaned.join(", ")}` : ""}
              {trace.response_handling.selection ? ` · contact chosen by ${trace.response_handling.selection.how}${trace.response_handling.selection.resolved ? ` (${trace.response_handling.selection.resolved})` : ""}` : ""}
              {trace.response_handling.contact_suggestions?.length
                ? ` · fuzzy/phonetic contact suggestions (customer must choose): ${trace.response_handling.contact_suggestions.map((c) => c.name).join(", ")}`
                : ""}
            </span>
            {trace.response_handling.validation_errors.length > 0 && (
              <span className="block text-[11px] text-red-700">validation: {trace.response_handling.validation_errors.join(" | ")}</span>
            )}
            {trace.response_handling.recovery_llm_calls > 0 && (
              <span className="block text-[11px] text-amber-700" data-testid="tech-recovery-cost">
                recovery: {trace.response_handling.recovery_llm_calls} extra LLM call(s), {n(trace.response_handling.recovery_usage.input_tokens)} in /{" "}
                {n(trace.response_handling.recovery_usage.output_tokens)} out tokens, {cost(trace.response_handling.recovery_estimated_cost)},{" "}
                {trace.response_handling.recovery_latency_ms.toFixed(0)} ms
              </span>
            )}
          </Row>
        )}
        <Row label="Tokens" testid="tech-tokens">
          {t.llm_calls === 0 ? (
            "0 (no LLM call)"
          ) : (
            <>
              in {n(u.input_tokens)} (cached {n(u.cached_input_tokens)}) · out {n(u.output_tokens)} (reasoning {n(u.reasoning_tokens)})
              {u.source === "estimated" ? (
                <span className="block text-[11px] text-amber-700">estimated from request size (mock)</span>
              ) : (
                <span className="block text-[11px] text-slate-500">measured (reported by the provider)</span>
              )}
            </>
          )}
        </Row>
        <Row label="Estimated cost" testid="tech-cost">
          {cost(t.estimated_cost)}
        </Row>
        <Row label="Latency" testid="tech-latency">
          total {t.latency_ms.total?.toFixed(1)} ms · language {t.latency_ms.language_detection?.toFixed(2) ?? "–"} · classifier{" "}
          {t.latency_ms.classifier.toFixed(1)} · LLM {t.latency_ms.llm.toFixed(1)} · tools {t.latency_ms.tools.toFixed(2)}
          <span className="block text-[11px] text-slate-500">measured on the server</span>
        </Row>
        {(trace.errors.length > 0 || trace.disagreements.length > 0 || trace.notes.length > 0) && (
          <Row label="Errors / notes">
            <ul className="space-y-0.5">
              {trace.errors.map((e, i) => (
                <li key={`e${i}`} className="text-red-700">
                  {e.kind}: {e.detail}
                </li>
              ))}
              {trace.disagreements.map((d, i) => (
                <li key={`d${i}`} className="text-amber-700">
                  {JSON.stringify(d)}
                </li>
              ))}
              {trace.notes.map((x, i) => (
                <li key={`n${i}`} className="text-slate-600">
                  {x}
                </li>
              ))}
            </ul>
          </Row>
        )}
      </dl>
    </section>
  );
}

const OUTCOME: Record<string, string> = { grounded_answer: "Grounded answer (FAQ knowledge base)", escalated: "Escalated to Sole support" };
const SOURCE: Record<string, string> = {
  direct_faq: "direct FAQ answer (no LLM call)",
  record_text_no_llm: "FAQ record text (no LLM: predictive mode or no provider)",
  record_text_llm_unavailable: "FAQ record text (LLM unavailable)",
  record_text_llm_unusable: "FAQ record text (LLM reply unusable; no extra correction call)",
  record_text_after_check: "FAQ record text (LLM reply failed the grounding check)",
  cache: "cached answer (same knowledge-base version, no LLM call)",
  llm: "composed by the LLM from the retrieved records",
  record_text_translation_not_allowed: "English FAQ record (the iTaukei answer may not be used, so it is not translated at runtime either)",
};

/** Customer support (RAG): gate, retrieval, decision and grounding. Similarity scores are NOT probabilities. */
const MODE_LABEL: Record<string, string> = {
  tfidf: "TF-IDF",
  semantic: "semantic embeddings",
  hybrid: "hybrid (TF-IDF + semantic, RRF)",
  hybrid_tfidf_relevance: "hybrid ranking, TF-IDF relevance (iTaukei / mixed question: embedding model not validated for this language)",
};
const SCORE_MEANING: Record<string, string> = {
  tfidf: "score = TF-IDF word + character cosine similarity (vocabulary overlap, not a probability)",
  semantic: "score = embedding cosine similarity (meaning, not a probability)",
  hybrid: "score = calibrated relevance (mean of each score ÷ its threshold; 1.0 = at threshold); ranked by reciprocal rank fusion",
  hybrid_tfidf_relevance: "score = TF-IDF score ÷ TF-IDF threshold (1.0 = at threshold); ranked by reciprocal rank fusion",
};
const RESOLUTION_LABEL: Record<SupportResolution["kind"], string> = {
  independent: "independent question (fresh retrieval, previous topic not used)",
  follow_up: "follow-up (rewritten into a standalone query with the previous topic)",
  follow_up_candidate: "possible follow-up",
  ambiguous: "ambiguous (clarifying question asked, no retrieval)",
  action_transition: "support → financial action (secure workflow; support topic cleared)",
};

function ResolutionRow({ r }: { r: SupportResolution }) {
  return (
    <Row label="Question type" testid="tech-support-resolution">
      <span className="font-semibold">{RESOLUTION_LABEL[r.kind] ?? r.kind}</span>
      <span className="block text-slate-500">previous topic: {r.previous_topic ?? "none"}</span>
      {r.resolved_query && <span className="block">standalone retrieval query: “{r.resolved_query}”</span>}
      {r.reason && <span className="block text-slate-500">{r.reason}</span>}
    </Row>
  );
}

function RetrieverComparison({ d }: { d: RetrieverDiagnostics }) {
  const fmt = (xs?: { faq_id: string; score: number }[] | null) =>
    xs && xs.length ? xs.map((x) => `${x.faq_id} ${x.score.toFixed(3)}`).join(" · ") : "–";
  return (
    <Row label="Retrievers" testid="tech-support-retrievers">
      <span className="block">TF-IDF: {fmt(d.tfidf)}</span>
      <span className="block">semantic: {d.semantic ? fmt(d.semantic) : d.note ?? "–"}</span>
      {d.hybrid && (
        <span className="block">
          hybrid (RRF): {d.hybrid.map((x) => `${x.faq_id} ${x.score.toFixed(2)} (ranks ${x.tfidf_rank}/${x.semantic_rank})`).join(" · ")}
        </span>
      )}
      <span className="block text-slate-500">top results of each retriever for the final query (development view; not shown in production)</span>
    </Row>
  );
}

function SupportRows({ s }: { s: TraceSupport }) {
  const lk = s.lookups?.[s.lookups.length - 1];
  return (
    <>
      <Row label="Support gate" testid="tech-support-gate">
        <span className="font-semibold">{s.gate?.kind ?? "–"}</span> · {s.gate?.reason}
        {s.gate?.note && <span className="block text-slate-500">{s.gate.note}</span>}
        <span className="block text-slate-500">
          intent classifier: {s.classifier_intent ?? "–"}
          {s.classifier_confidence != null ? ` (classification confidence ${pct(s.classifier_confidence)})` : ""} · knowledge base {s.kb_version} · mode{" "}
          {s.mode === "academic_demo" ? "academic demonstration (drafts allowed; customers see one Academic Demo Mode indicator)" : "production (approved records only)"}
        </span>
      </Row>
      {(lk?.resolution || s.resolution) && <ResolutionRow r={(lk?.resolution ?? s.resolution)!} />}
      {lk && (
        <Row label="Retrieval" testid="tech-support-retrieval">
          <span className="block">original: “{lk.original_query}”</span>
          {lk.normalization.synonyms && lk.normalization.synonyms.length > 0 && (
            <span className="block" data-testid="tech-support-synonyms">
              Sole terminology added: {lk.normalization.synonyms.map((x) => `${x.phrase} → ${x.canonical}`).join(", ")}
            </span>
          )}
          {lk.normalization.normalized_query && <span className="block">normalized query: “{lk.normalization.normalized_query}”</span>}
          {lk.normalization.tool_query_guard && <span className="block text-amber-700">{lk.normalization.tool_query_guard.note}</span>}
          <span className="block">
            retrieval query: “{lk.retrieval_query}” ({lk.normalization.variant}
            {lk.normalization.glossary_words.length ? `; iTaukei glossary: ${lk.normalization.glossary_words.join(", ")} (draft)` : ""}
            {lk.normalization.llm_translation ? `; LLM translation: “${lk.normalization.llm_translation}”` : ""}
            {lk.normalization.spelling_corrections ? `; spelling: ${Object.entries(lk.normalization.spelling_corrections).map(([k, v]) => `${k}→${v}`).join(", ")}` : ""}
            {lk.normalization.cleaned ? `; amounts / contact names removed` : ""})
          </span>
          <span className="block text-slate-500" data-testid="tech-support-mode">
            mode <span className="font-semibold text-navy-900">{MODE_LABEL[lk.retrieval_mode ?? "tfidf"]}</span> · threshold {lk.threshold} · top-k{" "}
            {lk.top_k} · retrieval {lk.latency_ms} ms · {SCORE_MEANING[lk.retrieval_mode ?? "tfidf"]}
            {lk.category_filter ? ` · category filter: ${lk.category_filter}` : " · no category filter"}
            {s.cache ? ` · cache: ${s.cache.used ? "used" : s.cache.eligible ? "not found (stored after this answer)" : "not applicable"}` : ""}
          </span>
          {lk.mode_note && <span className="block text-amber-700">{lk.mode_note}</span>}
          <table className="mt-1 w-full text-[11px]" data-testid="tech-support-hits">
            <thead>
              <tr className="text-left text-slate-500">
                <th className="pr-1 font-medium">FAQ</th>
                <th className="pr-1 font-medium">score</th>
                {lk.retrieval_mode === "hybrid" && <th className="pr-1 font-medium">TF-IDF / semantic</th>}
                <th className="font-medium">status</th>
              </tr>
            </thead>
            <tbody>
              {lk.candidates.slice(0, 5).map((h) => (
                <tr key={h.faq_id} className={h.eligible && h.score >= lk.threshold ? "text-navy-900" : "text-slate-400"}>
                  <td className="pr-1 align-top">
                    {h.faq_id} {h.question}
                  </td>
                  <td className="pr-1 align-top tabular-nums">{h.score.toFixed(3)}</td>
                  {lk.retrieval_mode === "hybrid" && (
                    <td className="pr-1 align-top tabular-nums">
                      {(h.tfidf_score ?? 0).toFixed(3)} / {(h.semantic_score ?? 0).toFixed(3)}
                    </td>
                  )}
                  <td className="align-top">{h.eligible ? (h.demo_content ? "draft (demo)" : "approved") : h.eligibility.split(":")[0]}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <span className="block">
            decision: <span className="font-semibold">{lk.decision}</span> ({lk.reason}) · direct answer: {lk.direct.eligible ? "yes" : "no"} – {lk.direct.why}
          </span>
          {lk.withheld_match && <span className="block text-amber-700">best match {lk.withheld_match.faq_id} not usable: {lk.withheld_match.reason}</span>}
          {lk.conflict && <span className="block text-amber-700">conflict {lk.conflict.faq_ids.join(" / ")}: {lk.conflict.reason}</span>}
          <span className="block">selected FAQ ids: {lk.hits.length ? lk.hits.map((h) => h.faq_id).join(", ") : "none"}</span>
        </Row>
      )}
      {lk?.diagnostics && lk.diagnostics.tfidf && <RetrieverComparison d={lk.diagnostics} />}
      {s.answer && (
        <Row label="Support answer" testid="tech-support-answer">
          <span className="font-semibold">{s.answer.kind === "prepared_answer" ? "prepared answer (no LLM text)" : "LLM-generated from the FAQ record(s)"}</span>
          <span className="block">
            matched FAQ {s.answer.faq_id} · retrieval confidence {s.answer.retrieval_confidence.toFixed(3)} (similarity score, not a probability) · answer
            language {s.answer.language ?? "–"}
          </span>
          <span className="block">
            provenance: {s.answer.provenance ?? "–"}
            {s.answer.status ? ` · status ${s.answer.status}` : ""}
          </span>
          {s.answer.provenance_note && <span className="block text-slate-500">{s.answer.provenance_note}</span>}
          {s.answer.prepared_unavailable && <span className="block text-amber-700">prepared answer not used: {s.answer.prepared_unavailable}</span>}
        </Row>
      )}
      {s.outcome && (
        <Row label="Support outcome" testid="tech-support-outcome">
          <span className="font-semibold">{OUTCOME[s.outcome] ?? s.outcome}</span>
          {s.answer_source && <span className="block">source: {SOURCE[s.answer_source] ?? s.answer_source}</span>}
          {s.faq_ids_used && <span className="block">grounded on: {s.faq_ids_used.join(", ")}{s.demo_content ? " (unverified demo content)" : ""}</span>}
          {s.translation && <span className="block">translation: {s.translation.replace(/_/g, " ")}</span>}
          {s.grounding_notes && s.grounding_notes.length > 0 && <span className="block text-amber-700">{s.grounding_notes.join("; ")}</span>}
          {s.escalation_reason && (
            <span className="block">
              escalation reason: {s.escalation_reason.replace(/_/g, " ")} · contact details {s.contact_verified ? "from the knowledge base" : "generic"} · ticket
              created: no
            </span>
          )}
          {s.knowledge_gap && <span className="block">knowledge gap recorded: {s.knowledge_gap.gap_id}{s.knowledge_gap.stored_text ? "" : " (question withheld)"}</span>}
        </Row>
      )}
    </>
  );
}

// Buckets: observable events only (references, resolution, eligibility, consolidation, drafts). Never recipient balances.
function fmtEvent(e: { event: string } & Record<string, unknown>): string {
  const skip = new Set(["event"]);
  const parts = Object.entries(e)
    .filter(([k, v]) => !skip.has(k) && v !== null && v !== undefined && !(Array.isArray(v) && v.length === 0))
    .map(([k, v]) => `${k}=${Array.isArray(v) ? v.map((x) => (typeof x === "object" ? JSON.stringify(x) : String(x))).join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v)}`);
  return `${e.event}${parts.length ? ": " + parts.join(" · ") : ""}`;
}

function BucketRows({ b }: { b: TraceBuckets }) {
  const res = (b.resolution ?? {}) as Record<string, { status?: string; name?: string; customer_wrote?: string } | boolean>;
  return (
    <>
      {b.references && Object.keys(b.references).length > 0 && (
        <Row label="Bucket references" testid="tech-bucket-refs">
          {Object.entries(res)
            .filter(([, v]) => typeof v === "object")
            .map(([k, v]) => {
              const r = v as { status?: string; name?: string; customer_wrote?: string; recipient?: string };
              return (
                <span key={k} className="block">
                  {k.replace("_", " ")}: “{r.customer_wrote}” → <span className="font-semibold">{r.name ?? r.status ?? (r.recipient ? `recipient ${r.recipient}` : "?")}</span>
                </span>
              );
            })}
          {res.consolidation_request === true && <span className="block">consolidation requested by the customer</span>}
        </Row>
      )}
      {b.events.length > 0 && (
        <Row label="Bucket events" testid="tech-bucket-events">
          <ul className="flex flex-col gap-0.5">
            {b.events.map((e, i) => (
              <li key={i} className="font-mono text-[11px]">
                {fmtEvent(e)}
              </li>
            ))}
          </ul>
        </Row>
      )}
      {b.budget_plan && (
        <Row label="Budget plan" testid="tech-budget-plan">
          {b.budget_plan.plan_id} v{b.budget_plan.version} · income {b.budget_plan.income ?? "not stated"}
          {b.budget_plan.cadence ? ` / ${b.budget_plan.cadence}` : ""} · {b.budget_plan.lines} line(s) · planning figures only
        </Row>
      )}
      {b.creation_pending && (
        <Row label="Bucket creation" testid="tech-creation">
          waiting for: {b.creation_pending.stage} · {b.creation_pending.name ?? "?"} ({b.creation_pending.category_key ?? "category ?"})
        </Row>
      )}
      {typeof b.presentation_chars_kept_from_llm === "number" && b.presentation_chars_kept_from_llm > 0 && (
        <Row label="Context parsimony" testid="tech-bucket-parsimony">
          {b.presentation_chars_kept_from_llm} characters of presentation metadata kept out of the LLM context (≈{Math.round(b.presentation_chars_kept_from_llm / 4)} tokens, estimate; not billed savings)
        </Row>
      )}
    </>
  );
}
