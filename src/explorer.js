/* Saved artifacts are untrusted text. Escape every value before inserting HTML;
   model output, observations, and reference answers are never interpreted as markup. */
"use strict";
const $ = (selector) => document.querySelector(selector);
const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pretty = value => typeof value === "string" ? value : JSON.stringify(value, null, 2);
const num = value => value == null ? "—" : Number(value).toFixed(4);
const pct = value => value == null ? "—" : `${Math.round(value * 100)}%`;
const labels = {baseline_pass:"Baseline passed",accepted:"Accepted",rejected:"Rejected",baseline_fail:"Baseline failed",pending:"Incomplete",ungraded:"Ungraded"};
const state = {runs:[], experiment:null, current:null, data:null, tab:"trajectories", view:"experiment", comparison:null, continuation:0, turn:0, request:0, experimentRequest:0, tokenRequest:0, comparisonRequest:0};
const colors = {d:"#176c67", sigma:"#7155a1", delta:"#bb7622", d_think:"#467cb0", d_action:"#b85c65"};
Object.assign(colors, {d_all:"#498a96", w:"#7b8140", cumulative_prior_d:"#9b6449", signed_gap_mean:"#476b9d", through_token_score_sum:"#996123", through_token_score_mean:"#176c67", through_signed_gap_mean:"#476b9d", through_turn_d_sum:"#7155a1"});
state.replay = null; state.cohort = "all"; state.curves = {}; state.scales = {}; state.toy = {student:.7, teacher:.2};
state.curves["drift:w"] = false; state.curves["drift:cumulative_prior_d"] = false;
const curveLabels = {d:"Turn divergence d", delta:"Positive drift δ", sigma:"Selection score σ", d_think:"Reasoning mean", d_action:"Action mean", d_all:"All-token mean", w:"Prefix trust w", cumulative_prior_d:"Prior trust penalty", signed_gap_mean:"Signed log-ratio mean (k1)", through_token_score_sum:"Cumulative token score sum", through_token_score_mean:"Cumulative token score mean", through_signed_gap_mean:"Cumulative signed log-ratio mean", through_turn_d_sum:"Cumulative turn d sum", selected:"Selected turn", floor:"Baseline floor"};

function recordedMethod(sel) { return sel?.methodology || state.experiment?.metadata?.methodology || {}; }
function replaySettings(overrides={}) {
  const method = state.experiment?.metadata?.methodology || {};
  return {turn_aggregation:method.turn_aggregation || "recorded", think_weight:method.think_weight ?? .5,
    use_candidate_baseline_floor:method.use_candidate_baseline_floor ?? true, prefix_trust:method.prefix_trust || "excess",
    selection_method:method.selection_method || "drift_onset", ...overrides};
}
function replaySelection(sel, config) {
  /* This presentation-only calculator replays the recorded scalar equations. It
     never changes collection, creates a rollout, or copies an outcome to another
     turn. Keep it in one place for question and run views. Float32 boundaries
     mirror the PyTorch selector; direct checks compare it with that selector.
     Near ties remain worth inspecting because device rounding can change them. */
  if (!sel?.d?.length) return {error:"No saved turn measurements"};
  const f = Math.fround, metrics = sel.per_turn_metrics || [];
  let values;
  if (config.turn_aggregation === "recorded") values = sel.d;
  else if (config.turn_aggregation === "token_mean") values = sel.d_all;
  else if (config.turn_aggregation === "thinking_only") values = sel.d_think;
  else if (config.turn_aggregation === "action_only") values = sel.d_action;
  else if (config.turn_aggregation === "segment_balanced" && sel.d_think?.length && sel.d_action?.length) {
    values = sel.d.map((_, i) => {
      const m = metrics[i];
      if (m?.think_tokens == null || m?.action_tokens == null) return null;
      return m.think_tokens > 0 && m.action_tokens > 0 ? config.think_weight*sel.d_think[i] + (1-config.think_weight)*sel.d_action[i] : sel.d_all?.[i];
    });
  }
  if (!values || values.length !== sel.d.length || !values.every(v => typeof v === "number" && Number.isFinite(v))) return {error:"This archive lacks the segment means or token counts needed for this aggregation"};
  const d = values.map(v => f(Math.max(0,v))), candidates = sel.candidate_turns;
  if (!candidates?.length || !candidates.every(i => Number.isInteger(i) && i >= 0 && i < d.length)) return {error:"No valid saved eligible-turn set"};
  const floor = config.use_candidate_baseline_floor && candidates.length >= 2 ? Math.min(...candidates.map(i=>d[i])) : 0;
  let prior = 0;
  const delta = [], w = [], sigma = [], cumulative_prior_d = [];
  d.forEach((value,i) => {
    const penalty = f(prior), trust = f(1/f(1+penalty)), jump = f(Math.max(0,f(value-(i ? d[i-1] : floor))));
    delta.push(jump); w.push(trust); sigma.push(f(trust*jump)); cumulative_prior_d.push(penalty);
    prior += config.prefix_trust === "none" ? 0 : config.prefix_trust === "raw" ? value : f(Math.max(0,f(value-floor)));
  });
  const raw = candidates.reduce((best,i)=>d[i] > d[best] ? i : best, candidates[0]);
  const drift = candidates.reduce((best,i)=>sigma[i] > sigma[best] ? i : best, candidates[0]);
  const mode = config.selection_method === "futurebridge_max" ? "futurebridge_max" : sigma[drift] > 0 ? "drift_onset" : "fallback_max_divergence";
  const selected = mode === "drift_onset" ? drift : raw;
  const ranked = candidates.map(i=>mode === "drift_onset" ? sigma[i] : d[i]).sort((a,b)=>b-a);
  // Build a new decision record rather than inheriting selected_* fields or
  // prefix budgets that belonged to the saved intervention at another turn.
  return {d, delta, w, sigma, cumulative_prior_d, baseline_floor:floor,
    d_all:sel.d_all, d_think:sel.d_think, d_action:sel.d_action, methodology:{...config,estimator:sel.methodology?.estimator},
    candidate_turns:[...candidates], num_turns:d.length, selected_turn:selected, selected_turn_1based:selected+1,
    selected_sigma:sigma[selected], selected_d:d[selected], selected_delta:delta[selected], selected_w:w[selected],
    futurebridge_turn:raw, futurebridge_turn_1based:raw+1, futurebridge_d:d[raw], differs_from_futurebridge:selected !== raw,
    selection_mode:mode, margin:ranked.length > 1 ? ranked[0]-ranked[1] : null,
    per_turn_metrics:d.map((value,i)=>({...metrics[i],turn:i,turn_1based:i+1,is_candidate:candidates.includes(i),
      d_s:value,delta_s:delta[i],w_s:w[i],sigma_s:sigma[i],cumulative_prior_d:cumulative_prior_d[i],
      is_selected:i===selected,is_futurebridge_selected:i===raw}))};
}
function selectorPresets() {
  return [
    ["Balanced 50/50", {turn_aggregation:"segment_balanced", think_weight:.5}],
    ["Token mean", {turn_aggregation:"token_mean"}],
    ["Action weight 75%", {turn_aggregation:"segment_balanced", think_weight:.25}],
    ["Thinking only", {turn_aggregation:"thinking_only"}],
    ["Action only", {turn_aggregation:"action_only"}],
    ["Zero floor + raw trust (legacy)", {turn_aggregation:"segment_balanced", think_weight:.5, use_candidate_baseline_floor:false, prefix_trust:"raw"}],
    ["Minimum floor + raw trust", {turn_aggregation:"segment_balanced", think_weight:.5, prefix_trust:"raw"}],
    ["Minimum floor + no trust", {turn_aggregation:"segment_balanced", think_weight:.5, prefix_trust:"none"}],
    ["Maximum balanced d", {turn_aggregation:"segment_balanced", think_weight:.5, selection_method:"futurebridge_max"}],
    ["Maximum token-mean d", {turn_aggregation:"token_mean", selection_method:"futurebridge_max"}],
  ].map(([label, choices])=>({label, config:{selection_method:"drift_onset", use_candidate_baseline_floor:true, prefix_trust:"excess", ...choices}}));
}
function curveControls(id, keys, overlays=["selected","floor"]) {
  return `<div class="curve-controls" role="group" aria-label="Visible chart curves">${[...keys,...overlays].map(key=>`<label><input type="checkbox" data-curve="${id}" data-key="${key}" ${state.curves[`${id}:${key}`] !== false ? "checked" : ""}><span class="dot" style="background:${colors[key] || "#8b969e"}"></span>${escapeHTML(curveLabels[key] || key)}</label>`).join("")}<label>Scale <select data-scale="${id}"><option value="linear">Linear</option><option value="log1p" ${state.scales[id] === "log1p" ? "selected" : ""}>log(1 + value)</option></select></label></div>`;
}

function badge(text, kind="") { return `<span class="tag ${kind}">${escapeHTML(text)}</span>`; }
function verdictBadge(grade) {
  const correct = grade?.verdict?.correct;
  return badge(correct === true ? "Judge: correct" : correct === false ? "Judge: incorrect" : grade?.status || "Not graded", correct === true ? "pass" : correct === false ? "fail" : "");
}
function notice(text) { return `<div class="notice">${escapeHTML(text)}</div>`; }
function disclosure(title, value, open=false, cls="") {
  return `<details class="${cls}" ${open ? "open" : ""}><summary>${escapeHTML(title)}</summary><pre>${escapeHTML(pretty(value))}</pre></details>`;
}
function highlightRaw(value) {
  // Color the recorded text without parsing or normalizing it. Escaping each
  // segment preserves literal ChatML/XML/HTML tags and prevents model output
  // from becoming executable markup. The code element's textContent stays exact.
  const text = String(value ?? "");
  const tags = /<\|[\w:-]+\|>|<\/?[A-Za-z][\w:-]*(?:\s[^<>]*?)?>/g;
  let html = "", end = 0;
  for (const match of text.matchAll(tags)) {
    const tag = match[0];
    const kind = tag.startsWith("<|") ? "boundary" : /^<\/?think\b/.test(tag) ? "thinking" : /^<\/?tool_call\b/.test(tag) ? "call" : /^<\/?tool_response\b/.test(tag) ? "response" : "markup";
    html += escapeHTML(text.slice(end, match.index)) + `<span class="syntax-${kind}">${escapeHTML(tag)}</span>`;
    end = match.index + tag.length;
  }
  return html + escapeHTML(text.slice(end));
}
function rawCode(text, cls="") { return `<pre class="raw-transcript ${cls}"><code>${highlightRaw(text)}</code></pre>`; }
function rawDisclosure(title, text) { return `<details class="prompt"><summary>${escapeHTML(title)}</summary>${rawCode(text)}</details>`; }
function apiURL(path, extra={}) {
  const params = new URLSearchParams({run:state.experiment?.id || "", ...extra});
  return `${path}?${params}`;
}
function questionParams() {
  return {question:state.current.id, attempt:state.current.attempt,
    ...(state.data?.steer_retry != null ? {retry:state.data.steer_retry} : {})};
}
async function getJSON(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}
function showError(error) {
  const el = $("#global-message");
  el.hidden = false; el.className = "notice error"; el.textContent = error.message;
}
function saveLocation() {
  if (state.view === "comparison") return;
  const params = new URLSearchParams({run:state.experiment.id, question:state.current.id, attempt:state.current.attempt, tab:state.tab});
  if (state.data?.steer_retry != null) params.set("retry", state.data.steer_retry);
  history.replaceState(null, "", `#${params}`);
}

async function refreshRuns() {
  try {
    const data = await getJSON("/api/runs");
    state.runs = data.runs;
    for (const [id, field, title] of [["dataset-filter","dataset","All datasets"],["student-filter","student","All students"]]) {
      const select = $(`#${id}`), previous = select.value;
      select.innerHTML = `<option value="">${title}</option>` + [...new Set(data.runs.map(r => r[field]))].sort().map(v => `<option value="${escapeHTML(v)}">${escapeHTML(v)}</option>`).join("");
      if ([...select.options].some(o => o.value === previous)) select.value = previous;
    }
    const el = $("#global-message");
    el.hidden = !data.warnings.length; el.className = "notice"; el.textContent = data.warnings.join("\n");
    const hash = new URLSearchParams(location.hash.slice(1));
    await filterRuns(state.experiment?.id || hash.get("run"), hash);
    if (hash.get("view") === "comparison") await showComparison(hash.get("left"), hash.get("right"));
  } catch (error) { showError(error); }
}
async function filterRuns(preferred, hash=null) {
  const runs = state.runs.filter(r => (!$("#dataset-filter").value || r.dataset === $("#dataset-filter").value) && (!$("#student-filter").value || r.student === $("#student-filter").value));
  $("#run-select").innerHTML = runs.map(r => `<option value="${escapeHTML(r.id)}">${escapeHTML(r.id)} · ${escapeHTML(r.stage)}</option>`).join("");
  if (!runs.length) {
    ++state.request; ++state.experimentRequest; ++state.tokenRequest;
    state.experiment = null; state.current = null; state.data = null;
    $("#stats").innerHTML = ""; $("#questions").innerHTML = ""; $("#question-count").textContent = "0 questions";
    $("#detail").innerHTML = '<p class="empty">No matching runs. Put experiment folders under runs/ and refresh.</p>';
    return;
  }
  $("#run-select").value = runs.some(r => r.id === preferred) ? preferred : runs[0].id;
  await loadExperiment($("#run-select").value, hash);
}
async function loadExperiment(name, hash=null) {
  state.view = "experiment";
  $("#stats").hidden = false;
  ++state.comparisonRequest;
  $("#compare-runs").setAttribute("aria-pressed", "false");
  const request = ++state.experimentRequest;
  ++state.request; ++state.tokenRequest;
  $("#detail").innerHTML = '<p class="empty">Loading experiment…</p>';
  try {
    const experiment = await getJSON(`/api/experiment?${new URLSearchParams({run:name})}`);
    if (request !== state.experimentRequest) return;
    state.experiment = experiment; state.current = null; state.data = null;
    state.replay = replaySettings({turn_aggregation:"token_mean"});
    const counts = experiment.counts, summaries = experiment.summaries;
    const steering = summaries.steering;
    const stats = [
      [experiment.questions.length, "attempts"],
      [`${counts.baseline_pass || 0}/${experiment.questions.length}`, "baseline correct"],
      [summaries.grading?.incorrect ?? "—", "failed"],
      [steering ? `${steering.accepted_candidates}/${steering.failed_trajectories_total}` : "—", "interventions accepted"],
    ];
    $("#stats").innerHTML = stats.map(([value,label]) => `<span><strong>${escapeHTML(value)}</strong> ${label}</span>`).join('<span class="separator" aria-hidden="true">·</span>');
    if (hash && ["trajectories","selection","artifacts"].includes(hash.get("tab"))) state.tab = hash.get("tab");
    const desired = hash?.get("question");
    let q = experiment.questions.find(q => q.id === desired && q.attempt === Number(hash.get("attempt") || 0));
    q ||= visibleQuestions()[0];
    renderQuestions();
    if (q) await loadQuestion(q, hash?.get("retry"));
    else $("#detail").innerHTML = '<p class="empty">No questions match the current filters.</p>';
  } catch (error) { if (request === state.experimentRequest) showError(error); }
}
function visibleQuestions() {
  const search = $("#search").value.toLowerCase(), filter = $("#outcome-filter").value;
  return (state.experiment?.questions || []).filter(q => (!search || `${q.id} ${q.question}`.toLowerCase().includes(search)) && (!filter || (filter === "different" ? q.differs_from_futurebridge : q.outcome === filter)));
}
function renderQuestions() {
  const questions = visibleQuestions();
  $("#question-count").textContent = `${questions.length} of ${state.experiment?.questions.length || 0} question attempts`;
  $("#questions").innerHTML = questions.map(q => {
    const active = state.current?.id === q.id && state.current?.attempt === q.attempt;
    return `<button class="question ${active ? "active" : ""}" data-question="${escapeHTML(q.id)}" data-attempt="${q.attempt}" aria-pressed="${active}">
      <span class="question-top"><strong class="mono">${escapeHTML(q.id)}</strong>${badge(labels[q.outcome], ["baseline_pass","accepted"].includes(q.outcome) ? "pass" : ["rejected","baseline_fail"].includes(q.outcome) ? "fail" : "")}</span>
      <span class="question-title">${escapeHTML(q.question)}</span>
      <span class="small muted">Attempt ${q.attempt + 1}${q.selected_turn != null ? ` · teacher replaces turn ${q.selected_turn}` : ""}${q.total_continuations != null ? ` · ${q.successful_continuations}/${q.total_continuations} correct` : ""}${q.differs_from_futurebridge ? " · ≠ FutureBridge" : ""}</span>
    </button>`;
  }).join("") || '<p class="empty">No matching questions.</p>';
}
async function loadQuestion(q, retry=null) {
  state.view = "experiment";
  $("#stats").hidden = false;
  ++state.comparisonRequest;
  $("#compare-runs").setAttribute("aria-pressed", "false");
  const request = ++state.request;
  ++state.tokenRequest;
  state.current = q; state.data = null; state.continuation = 0;
  renderQuestions();
  $("#detail").innerHTML = '<p class="empty">Reading saved trajectory…</p>';
  try {
    const data = await getJSON(apiURL("/api/trajectory", {question:q.id, attempt:q.attempt, ...(retry != null ? {retry} : {})}));
    if (request !== state.request) return;
    state.data = data; state.turn = data.selection?.selected_turn ?? 0;
    renderDetail(); saveLocation();
  } catch (error) { if (request === state.request) { $("#detail").innerHTML = notice(error.message); } }
}

function gradeSummary(grade, status, title="Judge evaluation") {
  const correct = grade?.verdict?.correct;
  return `<div class="grade-summary ${correct === true ? "pass" : correct === false ? "fail" : ""}">
    <div class="row between"><strong>${escapeHTML(title)}</strong>${verdictBadge(grade)}</div>
    <div class="small muted">End of saved trajectory · ${escapeHTML(status || "incomplete")}</div>
    ${grade?.verdict?.reason ? disclosure("Judge reason", grade.verdict.reason) : ""}
  </div>`;
}
function turnCard(t, kind="", note="") {
  /* Preserve malformed saved arguments. */
  const label = t.actor === "teacher" ? "Teacher" : "Student";
  const action = t.tool_calls.length ? "Calls a tool" : t.finish_reason === "length" ? "Token limit reached" : "Final response";
  const following = (t.following_messages || []).map(message => `<article class="tool-message" data-after-turn="${t.turn}">
    <div class="message-head"><strong>${message.role === "tool" ? `Tool response · ${escapeHTML(message.names.join(", "))}` : `${escapeHTML(message.role)} message`}</strong>
    <span>${message.source === "saved_prompt" ? "Exact ChatML from the next saved request" : "Saved message content · no rendered ChatML available"}</span></div>
    ${rawCode(message.raw_text, "tool-transcript")}</article>`).join("");
  return `<article class="turn ${kind} ${t.actor === "teacher" ? "teacher" : ""} ${t.turn === state.turn ? "focused" : ""}" data-turn-card="${t.turn}">
    <div class="turn-head"><div class="row between"><strong>${label} · Assistant turn ${t.turn + 1}</strong>${badge(note || action, t.actor === "teacher" ? "teacher" : "student")}</div>
      <div class="small muted">${escapeHTML(t.model || "")}${t.tokens ? ` · ${t.tokens.toLocaleString()} generated tokens` : ""}${t.seconds != null ? ` · ${Number(t.seconds).toFixed(1)}s` : ""} · ${escapeHTML(t.finish_reason || "unknown finish")}</div></div>
    ${t.raw_text ? rawCode((t.generation_prefix || "") + t.raw_text, "assistant-transcript") : '<p class="empty">No raw generation was saved. Download the artifact to inspect the available fields.</p>'}
    ${t.reasoning_info ? `<div class="reasoning-status">Thinking requested: ${t.reasoning_info.requested === true ? "yes" : t.reasoning_info.requested === false ? "no" : "unknown"} · Generated reasoning: ${t.reasoning_info.has_reasoning ? `${t.reasoning_info.reasoning_characters.toLocaleString()} characters` : "empty"} · Reasoning in student input: ${t.reasoning_info.passed_to_student ? "present" : "absent"}</div>` : ""}
    ${t.thinking_fallback_used ? `<div class="small muted fallback-note">Thinking fallback used; the recorded raw generation is shown above.</div>` : ""}
    ${t.generation_history?.length ? rawDisclosure("Earlier teacher generation before fallback",t.generation_history.map(h => (h.generation_prefix || "") + h.raw_text).join("\n")) : ""}
    </article>${following}`;
}
function transcriptIntro() {
  return `<div class="transcript-guide"><p><strong>One assistant turn = one model response</strong> containing reasoning and a tool call or answer. <code>&lt;|im_end|&gt;</code> closes that message; tool results and later responses follow below.</p>
    <div class="syntax-legend"><span class="syntax-boundary">ChatML boundaries</span><span class="syntax-thinking">&lt;think&gt;</span><span class="syntax-call">&lt;tool_call&gt;</span><span class="syntax-response">&lt;tool_response&gt;</span></div>
    <div class="small muted">Generations are verbatim. Assistant role headers come from the saved request; tool-response blocks come from the next saved request when available.</div></div>`;
}
function timeline() {
  const d = state.data, selected = d.selection?.selected_turn;
  return `<nav class="timeline" aria-label="Original assistant turns">${d.original_turns.map(t => `<button class="turn-button ${t.turn === selected ? "selected" : ""} ${t.turn === state.turn ? "inspected" : ""}" data-turn="${t.turn}" title="Jump to the full response and tool results for assistant turn ${t.turn + 1}">Assistant turn ${t.turn + 1}${t.turn === selected ? " · teacher replaces" : ""}${t.turn === d.selection?.futurebridge_turn ? " · FutureBridge" : ""}</button>`).join('<span class="muted small" aria-hidden="true">→</span>')}</nav>`;
}
function renderDetail() {
  const d = state.data, task = d.task;
  if (!task) { $("#detail").innerHTML = '<p class="empty">No saved episode exists yet for this planned attempt.</p>'; return; }
  const outcome = d.grade?.verdict?.correct === true ? "baseline_pass" : d.candidate_status === "completed" ? (d.validation?.accepted ? "accepted" : "rejected") : d.candidate_status ? "pending" : d.grade?.verdict?.correct === false ? "baseline_fail" : "ungraded";
  $("#detail").innerHTML = `${d.warnings.map(notice).join("")}
    ${d.candidate_status && d.candidate_status !== "completed" ? notice(`Saved steering status: ${d.candidate_status}. This candidate is not a completed steering evaluation.`) : ""}
    ${(d.infrastructure_errors || []).map(e=>notice(`Continuation ${e.continuation+1} · ${e.service || "infrastructure"}: ${e.message || "No saved error message"}`)).join("")}
    ${d.steer_retry != null && d.steer_retry !== d.retries.at(-1) ? notice("Viewing an earlier steering retry. The experiment totals and sidebar describe the latest retries.") : ""}
    <section class="panel">
      <div class="row between"><div class="row"><strong class="mono">${escapeHTML(d.question_id)}</strong>${badge(`Attempt ${d.attempt + 1}`)}${badge(labels[outcome])}${d.baseline ? badge(d.baseline.status) : ""}</div>
        ${d.retries.length ? `<label>Steering retry <select id="retry-select">${d.retries.map(r => `<option value="${r}" ${r === d.steer_retry ? "selected" : ""}>s${r}${r === d.retries.at(-1) ? " · latest" : ""}</option>`).join("")}</select></label>` : ""}</div>
      <div id="question-text">${escapeHTML(task.question)}</div>
      <div class="reference"><strong>Reference answer</strong><span class="text">${escapeHTML(pretty(task.answer))}</span></div>
      <div class="small muted" style="margin-top:9px">${escapeHTML(pretty(task.reasoning_types || ""))}</div>
      ${timeline()}
      <div class="muted small">${d.selection ? `The teacher replaces assistant turn ${d.selection.selected_turn + 1}. Earlier responses and tool results are shared; the full original and steered branches appear below.` : "Original student trajectory; no steering selection is recorded."}</div>
    </section>
    <div class="tabs" role="tablist" aria-label="Explorer views">${[["trajectories","Trajectories"],["selection","Selection & divergence"],["artifacts","Artifacts & settings"]].map(([key,title]) => `<button id="tab-${key}" role="tab" aria-controls="tab-content" aria-selected="${state.tab === key}" data-tab="${key}">${title}</button>`).join("")}</div>
    <div id="tab-content" role="tabpanel" aria-labelledby="tab-${state.tab}">${state.tab === "trajectories" ? renderTrajectories() : state.tab === "selection" ? renderSelection() : renderArtifacts()}</div>`;
}
function renderTrajectories() {
  const d = state.data, sel = d.selection, s = sel?.selected_turn;
  const context = d.initial_prompt ? rawDisclosure("Initial request · system instructions, tool definitions, and question", d.initial_prompt) : "";
  if (!sel) return `<h2>Full student trajectory · ${d.original_turns.length} assistant turns</h2>${context}
    <section aria-label="Full original trajectory">${d.original_turns.map(t => turnCard(t)).join("")}${gradeSummary(d.grade,d.baseline?.status)}</section>`;
  const prefix = d.original_turns.filter(t => t.turn < s);
  const c = d.continuations[state.continuation], val = d.validation;
  const acceptance = val ? `<div class="intervention-summary row">${badge(val.accepted ? "Intervention accepted" : "Intervention rejected", val.accepted ? "pass" : "fail")}<span><strong>${val.successful_continuations ?? 0}/${val.total_continuations ?? 0}</strong> continuations correct · threshold ${pct(val.acceptance_threshold ?? state.experiment.configs.steering?.steering?.acceptance_threshold)}${val.reason ? ` · ${escapeHTML(val.reason)}` : ""}</span></div>` : notice(`Steering status: ${d.candidate_status || "not started"}. Validation is not complete.`);
  return `${acceptance}${context}
    <section id="shared-prefix" aria-label="Shared conversation history">
      <h3>Shared history before the intervention · ${prefix.length} assistant turn${prefix.length === 1 ? "" : "s"}</h3>
      <p class="small muted">${prefix.length ? `Both branches keep these student responses and their tool results. They diverge at assistant turn ${s+1} below.` : "The teacher replaces the first assistant response, immediately after the initial request."}</p>
      ${prefix.map(t => turnCard(t, "", "Shared history")).join("")}
    </section>
    <div class="fork-label">The conversation branches here · assistant turn ${s+1}</div>
    <div class="comparison">
      <section aria-label="Original student branch"><div class="lane-title"><h3>Original student trajectory</h3>${verdictBadge(d.grade)}</div>
        ${d.original_turns.filter(t => t.turn >= s).map(t => turnCard(t, t.turn === s ? "replaced" : "", t.turn === s ? "Replaced in the other branch" : "Original student response")).join("")}
        ${gradeSummary(d.grade,d.baseline?.status)}
      </section>
      <section aria-label="Teacher intervention and student continuation"><div class="lane-title teacher"><h3>Teacher intervention → student continuation</h3>${c ? verdictBadge(c.grade) : ""}</div>
        <div class="continuations" aria-label="Student continuation">${d.continuations.map((item,i) => `<button data-continuation="${i}" class="${i === state.continuation ? "active" : ""}" aria-pressed="${i === state.continuation}">Continuation ${item.index + 1} · ${item.grade?.verdict?.correct === true ? "correct" : item.grade?.verdict?.correct === false ? "incorrect" : item.status}</button>`).join("")}</div>
        ${d.teacher ? turnCard(d.teacher, "teacher", "Single teacher response") : notice("Teacher replacement has not been generated yet.")}
        ${d.teacher?.reasoning.trim() && d.passed_teacher_message && !d.passed_teacher_message.reasoning && !d.passed_teacher_message.reasoning_content ? '<p class="small muted">The teacher’s full generation is shown above. Its &lt;think&gt; reasoning was removed from the student’s saved input.</p>' : ""}
        ${c ? `${c.turns.length ? `<div class="resume-label">Student resumes · ${c.student_turns ?? c.turns.length} new assistant turn${c.turns.length === 1 ? "" : "s"}</div>${c.turns.map(t => turnCard(t, "", "Student resumes")).join("")}` : notice("No new student response: the teacher answered directly. This continuation's verdict grades the teacher answer above.")}${gradeSummary(c.grade,c.status,`Continuation ${c.index+1} evaluation`)}` : '<p class="empty">No student continuation has been saved yet.</p>'}
      </section></div>`;
}

function chartSVG(selection, segment=false, id="drift", extraKeys=null, domain=[]) {
  const keys = extraKeys || (segment ? ["d_think","d_action","d_all","d"] : ["d","delta","sigma"]);
  const available = keys.filter(k => selection[k]?.length && state.curves[`${id}:${k}`] !== false);
  if (!available.length) return '<p class="empty">No curves selected. Use the checkboxes to show a curve.</p>';
  const count = selection.d.length, width = 850, height = 255, left = 58, right = 25, top = 20, bottom = 42;
  const floorVisible = !segment && selection.baseline_floor != null && state.curves[`${id}:floor`] !== false;
  const values = available.flatMap(k => selection[k]).filter(v=>typeof v === "number" && Number.isFinite(v));
  values.push(...domain.filter(v=>typeof v === "number" && Number.isFinite(v)));
  if (floorVisible) values.push(selection.baseline_floor);
  const transform = state.scales[id] === "log1p" ? v=>Math.sign(v)*Math.log1p(Math.abs(v)) : v=>v;
  const inverse = state.scales[id] === "log1p" ? v=>Math.sign(v)*Math.expm1(Math.abs(v)) : v=>v;
  const lower = Math.min(0,...values.map(transform)), upper = Math.max(.001,...values.map(transform));
  const range = (upper-lower)*1.12;
  const x = i => count === 1 ? width / 2 : left + i * (width-left-right) / (count-1);
  const y = value => height-bottom - (transform(value)-lower)/range * (height-top-bottom);
  let svg = `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Divergence and steering scores by original assistant turn, ${state.scales[id] === "log1p" ? "log one plus" : "linear"} scale">`;
  for (let i=0; i<=4; i++) {
    const value = inverse(lower+range*i/4), pos = y(value);
    svg += `<line x1="${left}" x2="${width-right}" y1="${pos}" y2="${pos}" stroke="#e6eaed"/><text x="${left-8}" y="${pos+4}" text-anchor="end">${value.toFixed(3)}</text>`;
  }
  if (state.curves[`${id}:selected`] !== false && selection.selected_turn != null) svg += `<line x1="${x(selection.selected_turn)}" x2="${x(selection.selected_turn)}" y1="${top}" y2="${height-bottom}" stroke="#7155a1" stroke-dasharray="4 4"/>`;
  if (floorVisible) svg += `<line x1="${left}" x2="${width-right}" y1="${y(selection.baseline_floor)}" y2="${y(selection.baseline_floor)}" stroke="#8b969e" stroke-dasharray="2 5"/>`;
  for (const key of available) {
    // A missing historical measurement breaks the line instead of becoming zero.
    let points = [];
    const flush = () => { if(points.length) svg += `<polyline points="${points.join(" ")}" fill="none" stroke="${colors[key]}" stroke-width="2"/>`; points = []; };
    selection[key].forEach((value,i) => {
      if (typeof value !== "number" || !Number.isFinite(value)) { flush(); return; }
      points.push(`${x(i)},${y(value)}`);
      svg += `<circle data-turn="${i}" cx="${x(i)}" cy="${y(value)}" r="${i === state.turn ? 6 : 4}" fill="${colors[key]}"><title>Assistant turn ${i+1} · ${escapeHTML(curveLabels[key] || key)} = ${num(value)}</title></circle>`;
    });
    flush();
  }
  for (let i=0; i<count; i++) svg += `<g data-turn="${i}"><rect x="${x(i)-21}" y="${height-bottom+5}" width="42" height="28" fill="transparent"/><text x="${x(i)}" y="${height-bottom+25}" text-anchor="middle">Turn ${i+1}</text></g>`;
  return svg + "</svg>";
}
function cohortRecords() {
  return (state.experiment.metadata?.selection_records || []).filter(r=>state.cohort === "multi" ? r.selection.candidate_turns.length > 1 : state.cohort === "completed" ? r.status === "completed" : state.cohort === "resumed" ? r.status === "completed" && r.student_resumed : true);
}
function positionSummary(records, hypothetical=false) {
  if (!records.length) return '<p class="empty">No saved selections in this cohort.</p>';
  const last = Math.max(...records.map(r=>Math.max(...r.selection.candidate_turns)))+1;
  const buckets = Array.from({length:Math.min(last,10)},(_,i)=>({label:i === 9 ? "10+" : `${i+1}`, picked:0,eligible:0,accepted:0,pending:0,expected:0}));
  const relative = [0,0,0,0];
  for (const r of records) {
    const s = r.selection, bucket = buckets[Math.min(s.selected_turn,9)];
    bucket.picked++; bucket.accepted += r.status === "completed" && r.validation?.accepted === true;
    bucket.pending += r.status !== "completed";
    for (const b of new Set(s.candidate_turns.map(i=>Math.min(i,9)))) buckets[b].eligible++;
    for (const i of s.candidate_turns) buckets[Math.min(i,9)].expected += 1/s.candidate_turns.length;
    const position = s.selected_turn/Math.max(1,s.d.length-1);
    relative[s.candidate_turns.length === 1 ? 0 : position < .25 ? 1 : position < .75 ? 2 : 3]++;
  }
  const max = Math.max(4,Math.ceil(Math.max(...buckets.map(b=>b.picked))/4)*4), width=740, height=220, left=42, bottom=42, top=24, slot=(width-left-15)/buckets.length;
  let svg = `<svg class="chart histogram" viewBox="0 0 ${width} ${height}" role="img" aria-label="${hypothetical ? "Hypothetical steering positions; outcomes unobserved" : "Recorded steering position histogram; green accepted, red rejected, gray incomplete"}">`;
  for (let i=0;i<=4;i++) { const v=max*i/4, y=height-bottom-v/max*(height-bottom-top); svg+=`<line x1="${left}" x2="${width-15}" y1="${y}" y2="${y}" stroke="#e6eaed"/><text x="${left-8}" y="${y+4}" text-anchor="end">${Number(v.toFixed(1))}</text>`; }
  buckets.forEach((b,i)=>{
    const x=left+slot*i+slot*.18, w=slot*.64, scale=(height-bottom-top)/max;
    let y=height-bottom;
    const segments=hypothetical ? [[b.picked,"#498a96"]] : [[b.accepted,"#3b8052"],[b.picked-b.accepted-b.pending,"#bc7770"],[b.pending,"#a5afb8"]];
    for (const [count,color] of segments) {
      y-=count*scale; svg+=`<rect x="${x}" y="${y}" width="${w}" height="${count*scale}" fill="${color}"><title>Turn ${b.label}: ${b.picked} selected / ${b.eligible} eligible${hypothetical ? "; rescue unobserved" : `; ${b.accepted} accepted, ${b.pending} incomplete`}</title></rect>`;
    }
    svg+=`<text x="${x+w/2}" y="${y-7}" text-anchor="middle">${b.picked}</text><text x="${x+w/2}" y="${height-15}" text-anchor="middle">Turn ${b.label}</text>`;
  });
  return `${svg}</svg><div class="chart-legend">${hypothetical ? "<span>Hypothetical choices · rescue outcomes unobserved</span>" : '<span><span class="dot" style="background:#3b8052"></span>Accepted</span><span><span class="dot" style="background:#bc7770"></span>Rejected</span><span><span class="dot" style="background:#a5afb8"></span>Incomplete</span>'}</div>
    <div class="scroll-table"><table><thead><tr><th>Original assistant turn</th><th>Selected</th><th>Eligible trajectories</th><th>Selected / eligible</th><th>Uniform-random expected count</th><th>${hypothetical ? "Rescue outcome" : "Accepted / completed selections"}</th></tr></thead><tbody>${buckets.map(b=>`<tr><th>${b.label}${b.label === "1" ? " (index 0)" : ""}</th><td>${b.picked}</td><td>${b.eligible}</td><td>${b.eligible ? pct(b.picked/b.eligible) : "—"}</td><td>${b.expected.toFixed(2)}</td><td>${hypothetical ? "Unobserved" : `${b.accepted}/${b.picked-b.pending}`}</td></tr>`).join("")}</tbody></table></div>
    <p class="small muted">Relative position: forced single eligible turn ${relative[0]} · first quarter ${relative[1]} · middle half ${relative[2]} · last quarter ${relative[3]}. Relative position uses the full original turn axis. Random counts are analytical expectations, with no simulated rollouts. Acceptance by turn is descriptive; the cases at different positions differ.</p>`;
}
function replayControls() {
  const c = state.replay;
  const options = (key, entries)=>entries.map(([value,label])=>`<option value="${value}" ${String(c[key]) === value ? "selected" : ""}>${label}</option>`).join("");
  return `<div class="replay-controls" id="selector-controls">
    <label>Turn aggregation<select data-replay="turn_aggregation">${options("turn_aggregation",[["recorded","Use recorded d"],["segment_balanced","Weighted segment means"],["token_mean","All-token mean"],["thinking_only","Thinking only"],["action_only","Action only"]])}</select></label>
    <label>Thinking weight α<input data-replay="think_weight" type="number" min="0" max="1" step=".05" value="${c.think_weight}" ${c.turn_aggregation !== "segment_balanced" ? "disabled" : ""}></label>
    <label>Baseline floor<select data-replay="use_candidate_baseline_floor">${options("use_candidate_baseline_floor",[["true","Minimum eligible d (if ≥2)"],["false","Zero"]])}</select></label>
    <label>Prefix trust<select data-replay="prefix_trust">${options("prefix_trust",[["excess","Sum of prior excess above floor"],["raw","Sum of all prior d"],["none","No prefix attenuation"]])}</select></label>
    <label>Selector<select data-replay="selection_method">${options("selection_method",[["drift_onset","Largest drift-onset score σ"],["futurebridge_max","Largest raw divergence d"]])}</select></label>
    <button id="reset-replay">Copy saved settings</button></div>`;
}
function replayChartDomain(saved, proposed) {
  // Both comparison plots share the range of the visible curves. This prevents
  // independent auto-scaling from making different magnitudes look identical.
  return [["saved-replay",saved],["custom-replay",proposed]].flatMap(([id,selection])=>["d","delta","sigma"]
    .filter(key=>state.curves[id+":"+key] !== false).flatMap(key=>selection[key] || []))
    .concat(...[["saved-replay",saved],["custom-replay",proposed]].filter(([id])=>state.curves[id+":floor"] !== false).map(([,s])=>s.baseline_floor));
}
function replayQuestion() {
  const sel=state.data.selection, replay=replaySelection(sel,state.replay);
  if (replay.error) return notice(replay.error);
  const same=replay.selected_turn === sel.selected_turn, keys=["d","delta","sigma"], domain=replayChartDomain(sel,replay);
  return `<div class="row">${badge(`Recorded turn ${sel.selected_turn+1}`,"teacher")}${badge(`Hypothetical turn ${replay.selected_turn+1}`,same ? "" : "student")}${badge(same ? "Same intervention boundary" : "Different intervention boundary")}</div>
    <p class="small muted">Hypothetical floor ${num(replay.baseline_floor)} · mode ${escapeHTML(replay.selection_mode)} · winning margin ${num(replay.margin)}${replay.margin != null && replay.margin < 1e-6 ? " · near tie: inspect rounding and candidate order" : ""}. ${same ? "This chooses the saved boundary; a fresh teacher sample can still produce another outcome." : "Rescue at this boundary is unobserved. The saved continuation belongs to the recorded choice."}</p>
    <div class="comparison"><div><h4>Recorded measurements and decision</h4>${curveControls("saved-replay",keys)}<div id="chart-saved-replay">${chartSVG(sel,false,"saved-replay",null,domain)}</div></div><div><h4>Hypothetical decision on the same scores</h4>${curveControls("custom-replay",keys)}<div id="chart-custom-replay">${chartSVG(replay,false,"custom-replay",null,domain)}</div></div></div>
    <div class="scroll-table"><table><thead><tr><th>Turn</th><th>Recorded d</th><th>Hypothetical d</th><th>δ</th><th>Prior penalty</th><th>w</th><th>σ</th><th>Eligible</th></tr></thead><tbody>${replay.d.map((v,i)=>`<tr data-turn="${i}" class="${i === replay.selected_turn ? "chosen" : ""}"><th><button data-turn="${i}">Turn ${i+1}${i === replay.selected_turn ? " · hypothetical choice" : ""}</button></th><td>${num(sel.d[i])}</td><td>${num(v)}</td><td>${num(replay.delta[i])}</td><td>${num(replay.cumulative_prior_d[i])}</td><td>${num(replay.w[i])}</td><td>${num(replay.sigma[i])}</td><td>${replay.candidate_turns.includes(i) ? "Yes" : "No"}</td></tr>`).join("")}</tbody></table></div>`;
}
function runAnalysisOutput() {
  const records=cohortRecords(), multi=records.filter(r=>r.selection.candidate_turns.length>1), completed=records.filter(r=>r.status === "completed");
  const accepted=completed.filter(r=>r.validation?.accepted), direct=completed.filter(r=>r.has_continuations && !r.student_resumed);
  const variants=[{label:"Current hypothetical controls",config:state.replay},...selectorPresets()];
  const method=state.experiment.metadata?.methodology;
  const reproducible=method && ["turn_aggregation","prefix_trust","use_candidate_baseline_floor","selection_method"].every(key=>method[key] != null);
  const replayMismatch=reproducible ? records.filter(r=>{
    const replay=replaySelection(r.selection,{...method,...r.selection.methodology});
    return replay.error || replay.selected_turn !== r.selection.selected_turn;
  }) : [];
  const rows=variants.map(v=>{
    const pairs=records.map(r=>({r, replay:replaySelection(r.selection,v.config)})).filter(p=>!p.replay.error);
    const changed=pairs.filter(p=>p.replay.selected_turn !== p.r.selection.selected_turn);
    return `<tr><th>${escapeHTML(v.label)}</th><td>${pairs.length}/${records.length}</td><td>${changed.length}/${pairs.length}</td><td>${changed.filter(p=>p.r.selection.candidate_turns.length>1).length}/${pairs.filter(p=>p.r.selection.candidate_turns.length>1).length}</td><td>${pairs.filter(p=>p.replay.selected_turn === 0).length}</td><td>${pairs.filter(p=>p.replay.selected_turn === p.replay.d.length-1).length}</td></tr>`;
  }).join("");
  const changed=records.map(r=>({r,replay:replaySelection(r.selection,state.replay)})).filter(p=>!p.replay.error && p.replay.selected_turn !== p.r.selection.selected_turn);
  const hypothetical=records.map(r=>({r,replay:replaySelection(r.selection,state.replay)})).filter(p=>!p.replay.error).map(({r,replay})=>({...r,selection:replay}));
  return `${replayMismatch.length ? notice(`${replayMismatch.length} saved choices cannot be reproduced with the archived settings in this browser. Inspect missing measurements, historical behavior, and rounding before interpreting hypothetical choices.`) : ""}<div class="summary-grid"><div><strong>${records.length}</strong><span>saved selections</span></div><div><strong>${multi.length}</strong><span>multiple eligible turns</span></div><div><strong>${records.length-multi.length}</strong><span>forced choices</span></div><div><strong>${accepted.length}/${completed.length}</strong><span>accepted / completed</span></div></div>
    <p class="small muted">Entire selected experiment, independent of sidebar search. ${records.length-completed.length} selections have incomplete evaluations. ${direct.length} completed interventions have no new student response (${direct.filter(r=>r.validation?.accepted).length} accepted); inspect these separately from resumed-student rescue.</p>
    ${positionSummary(records)}
    <details><summary>Hypothetical position distribution · ${hypothetical.length}/${records.length} replay coverage</summary>${positionSummary(hypothetical,true)}</details>
    <div class="row between" style="margin-top:18px"><h3>Which rules actually disagree?</h3><button id="download-selection-analysis">Download selection analysis JSON</button></div><p class="small muted">Presets vary the named choices from 50/50 + minimum floor + excess trust. Only the first row uses your current controls. The token estimator and eligible-turn set stay as recorded. No hypothetical acceptance rate is inferred.</p>
    <div class="scroll-table"><table><thead><tr><th>Rule</th><th>Replay coverage</th><th>Changed choices</th><th>Changed / multi-eligible cases</th><th>First turn</th><th>Last turn</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${changed.length ? `<details><summary>${changed.length} changed choices under the current hypothetical controls · open an example</summary><div class="scroll-table"><table><thead><tr><th>Question</th><th>Recorded turn</th><th>Hypothetical turn</th><th>Saved outcome at recorded turn</th></tr></thead><tbody>${changed.map(({r,replay})=>`<tr><td><button data-analysis-question="${escapeHTML(r.question_id)}" data-attempt="${r.attempt}">${escapeHTML(r.question_id)} · attempt ${r.attempt+1}</button></td><td>${r.selection.selected_turn+1}</td><td>${replay.selected_turn+1}</td><td>${r.status !== "completed" ? "Incomplete" : r.validation?.accepted ? "Accepted" : "Rejected"}</td></tr>`).join("")}</tbody></table></div></details>` : '<p class="small muted">No changed boundaries under these controls in this cohort.</p>'}`;
}
function runAnalysisPanel() {
  return `<section class="panel"><h2>Steering positions across this run</h2><label class="cohort-picker">Analysis cohort<select id="analysis-cohort">${[["all","All saved selections"],["multi","Multiple eligible turns only"],["completed","Completed steering evaluations"],["resumed","Completed, with new student responses"]].map(([v,label])=>`<option value="${v}" ${state.cohort === v ? "selected" : ""}>${label}</option>`).join("")}</select></label><div id="run-analysis-output">${runAnalysisOutput()}</div></section>`;
}
function cumulativePanel() {
  const sel=state.data.selection, rows=state.data.divergence_diagnostics || [];
  if (!rows.some(r=>r.available)) return notice("Aligned sampled-token scores are unavailable in this archive; cumulative token diagnostics are not reconstructed.");
  const keys=["through_token_score_mean","through_signed_gap_mean","through_token_score_sum","through_turn_d_sum"];
  // Token sums have a different unit and scale. Hide them initially, but keep
  // them selectable beside means; the independent curve switches make that explicit.
  for (const key of ["through_token_score_sum","through_turn_d_sum"]) if (state.curves[`cumulative:${key}`] == null) state.curves[`cumulative:${key}`]=false;
  const series={...sel,baseline_floor:null}; keys.forEach(key=>series[key]=rows.map(r=>r[key] ?? null));
  return `<section class="panel"><h3>Prefix accumulation and token outliers</h3><p class="small muted">Cumulative values include the inspected turn (≤s); “prior” values stop before it (&lt;s). Token sums, token means, and sums of turn means have different units. Prompt and observation tokens are excluded. The nonnegative score uses the saved estimator.</p>
    ${curveControls("cumulative",keys,["selected"])}<div id="chart-cumulative">${chartSVG(series,false,"cumulative",keys)}</div>
    <div class="scroll-table"><table><thead><tr><th>Turn</th><th>Token score sum</th><th>Signed k1 mean</th><th>Prior token score sum</th><th>Through token score sum</th><th>Through token mean</th><th>Prior turn d sum</th><th>Through turn d sum</th><th>Largest token / turn mass</th><th>exp cap hits</th></tr></thead><tbody>${rows.map(r=>`<tr data-turn="${r.turn}"><th><button data-turn="${r.turn}">Turn ${r.turn+1}</button></th><td>${num(r.token_score_sum)}</td><td>${num(r.signed_gap_mean)}</td><td>${num(r.prior_token_score_sum)}</td><td>${num(r.through_token_score_sum)}</td><td>${num(r.through_token_score_mean)}</td><td>${num(r.prior_turn_d_sum)}</td><td>${num(r.through_turn_d_sum)}</td><td>${pct(r.top_token_share)}</td><td>${r.exp_cap_tokens ?? "—"}</td></tr>`).join("")}</tbody></table></div>
    <p class="small muted">k1 = log p_student(y) − log p_teacher(y) can be negative on a sampled token or finite trace. k3 = exp(r) − 1 − r, r = log p_teacher(y) − log p_student(y), is nonnegative. The collector caps exp at r=20. The saved raw-model probabilities differ from the temperature/top-k/top-p sampling policy, so these are trajectory diagnostics rather than exact unbiased sequence-KL measurements.</p></section>`;
}
function klToy() {
  const q=state.toy.student,p=state.toy.teacher,qs=[q,1-q],ps=[p,1-p];
  const reverse=qs.map((v,i)=>v*Math.log(v/ps[i])),forward=ps.map((v,i)=>v*Math.log(v/qs[i]));
  const k3=qs.map((v,i)=>ps[i]/v-1-Math.log(ps[i]/v));
  return `<div class="replay-controls"><label>Student P(A): ${q.toFixed(2)}<input type="range" min=".01" max=".99" step=".01" value="${q}" data-toy="student"></label><label>Teacher P(A): ${p.toFixed(2)}<input type="range" min=".01" max=".99" step=".01" value="${p}" data-toy="teacher"></label></div>
    <div class="row">${badge(`Exact reverse KL: ${num(reverse[0]+reverse[1])}`)}${badge(`Exact forward KL: ${num(forward[0]+forward[1])}`)}</div>
    <div class="scroll-table"><table><thead><tr><th>Possible next token</th><th>Student q</th><th>Teacher p</th><th>log(q/p)</th><th>Reverse contribution q log(q/p)</th><th>Forward contribution p log(p/q)</th><th>k3 if sampled</th></tr></thead><tbody>${qs.map((v,i)=>`<tr><th>${i ? "B" : "A"}</th><td>${num(v)}</td><td>${num(ps[i])}</td><td>${num(Math.log(v/ps[i]))}</td><td>${num(reverse[i])}</td><td>${num(forward[i])}</td><td>${num(k3[i])}</td></tr>`).join("")}</tbody></table></div>
    <p class="small muted">The student-weighted mean of k3 is ${num(qs.reduce((s,v,i)=>s+v*k3[i],0))}, equal to reverse KL for this complete toy distribution. Individual vocabulary contributions can be negative; each exact KL sum is nonnegative. A single sampled token reveals one row, which cannot determine the full sum.</p>`;
}
function klLesson() {
  return `<details class="panel"><summary>KL learning lab · exact forward/reverse KL and what this run can show</summary><p>For a fixed prefix h, let q be the student distribution and p the teacher distribution.</p><div class="formula">Reverse KL = Σᵥ q(v|h) log[q(v|h) / p(v|h)]
Forward KL = Σᵥ p(v|h) log[p(v|h) / q(v|h)]</div>
    <p class="small muted">This two-token example is illustrative, independent of the real question. Move the probabilities to see how weighting by the student or teacher changes the penalty.</p><div id="kl-toy">${klToy()}</div>
    <p style="margin-top:12px">Reverse-KL distillation trains on student-visited outputs using teacher feedback. Steering NLL trains the student to reproduce an accepted teacher replacement. Selecting a turn with a KL diagnostic is a separate decision from choosing the training loss.</p>
    <p class="small muted">The real saved run has one student-sampled token and its two model log probabilities at each position. It has no full-vocabulary distributions or teacher-sampled scoring set for estimating forward KL. Swapping the sign of the sampled log-ratio does not produce forward KL. Computing those measurements requires new scoring; this view starts no model calls or training.</p>
    <p class="small"><a href="https://arxiv.org/html/2306.08543v6" target="_blank" rel="noopener noreferrer">MiniLLM: reverse-KL distillation</a> · <a href="https://joschu.net/blog/kl-approx.html" target="_blank" rel="noopener noreferrer">Schulman: sampled KL estimators</a></p></details>`;
}
function aggregationExample(sel) {
  const i=state.turn,m=sel.per_turn_metrics?.[i];
  if (!m || m.think_tokens == null || m.action_tokens == null) return "";
  const n=m.think_tokens+m.action_tokens,alpha=recordedMethod(sel).think_weight ?? .5;
  return `<section class="panel"><h3>Read the numbers · assistant turn ${i+1}</h3>${m.think_tokens && m.action_tokens ? `<div class="formula">d_all = (${m.think_tokens} × ${num(m.d_think)} + ${m.action_tokens} × ${num(m.d_action)}) / ${n} = ${num(m.d_all)}
d_balanced at α=${alpha} = ${alpha} × ${num(m.d_think)} + ${Number((1-alpha).toFixed(6))} × ${num(m.d_action)} = ${num(alpha*m.d_think+(1-alpha)*m.d_action)}</div><p class="small muted">Reasoning contributes ${pct(m.think_tokens/n)} of the all-token mean's weight. Segment balancing assigns ${pct(alpha)} to reasoning regardless of its length. Action means everything after the first generated &lt;/think&gt;: a tool call, answer, and any generated boundary tokens. It is not restricted to executable tool arguments.</p>` : `<p>No complete reasoning/action split is available here. The collector falls back to d_all for balanced aggregation. A missing &lt;/think&gt; can mean disabled thinking or truncation; the archived diagnostic can report d_action = d_all even with zero recorded action tokens. Treat action-only replay on this turn as that fallback.</p>`}
    <p class="small muted">The minimum floor is estimated from the completed trajectory, including later eligible turns. It is a retrospective reference, not an independently measured model-capacity gap. Prefix trust is a heuristic attenuation, not a calibrated probability that the history is correct.</p></section>`;
}
function weightSweep(sel) {
  return `<details><summary>Sensitivity to thinking weight · hold minimum floor and excess trust fixed</summary><div class="scroll-table"><table><thead><tr><th>Thinking / action weights</th><th>Hypothetical turn</th><th>Winning σ</th><th>Winner / runner-up margin</th></tr></thead><tbody>${[0,.25,.5,.75,1].map(alpha=>{
    const r=replaySelection(sel,{turn_aggregation:"segment_balanced",think_weight:alpha,use_candidate_baseline_floor:true,prefix_trust:"excess",selection_method:"drift_onset"});
    return r.error ? `<tr><th>${alpha} / ${1-alpha}</th><td colspan="3">${escapeHTML(r.error)}</td></tr>` : `<tr><th>${alpha} / ${1-alpha}</th><td>Turn ${r.selected_turn+1}</td><td>${num(r.sigma[r.selected_turn])}</td><td>${num(r.margin)}</td></tr>`;
  }).join("")}</tbody></table></div></details>`;
}
function renderSelection() {
  const d = state.data, sel = d.selection;
  if (!sel) return `<section class="panel"><h2>Offline selector controls for this run</h2>${replayControls()}</section>${runAnalysisPanel()}<p class="empty">No selection metrics are saved for this trajectory.${d.grade?.verdict?.correct === true ? " Baseline passes do not enter the steering pipeline." : ""}</p>${klLesson()}`;
  const metrics = sel.per_turn_metrics || sel.d.map((value,i) => ({turn:i,d_s:value,delta_s:sel.delta[i],w_s:sel.w[i],sigma_s:sel.sigma[i],is_candidate:sel.candidate_turns.includes(i),d_think:sel.d_think?.[i],d_action:sel.d_action?.[i],d_all:sel.d_all?.[i]}));
  const mode = sel.selection_mode;
  const rule = mode === "futurebridge_max" ? "This run selects the largest raw turn divergence (FutureBridge mode)." : mode === "fallback_max_divergence" ? "All eligible drift scores are zero; this run falls back to the largest raw divergence." : "This run selects the eligible turn with the largest drift-onset score σ. Ties go to the first eligible turn in the saved candidate order.";
  const floor = sel.baseline_floor ?? 0;
  const estimator = state.experiment.configs.steering?.steering?.estimator || "not recorded";
  const method = sel.methodology || state.experiment.metadata?.methodology || {};
  const aggregation = method.turn_aggregation;
  const balanced = aggregation === "segment_balanced";
  const weight = method.think_weight;
  const divergenceFormula = balanced ? `dₛ = ${weight ?? "recorded reasoning weight"} × d_think + ${weight == null ? "recorded action weight" : Number((1-weight).toFixed(6))} × d_action (use the available segment if one is absent)` : aggregation === "token_mean" ? "dₛ = mean divergence over all assistant-generated tokens" : aggregation === "thinking_only" ? "dₛ = d_think (thinking segment)" : aggregation === "action_only" ? "dₛ = d_action (action segment)" : "dₛ = saved turn divergence; aggregation was not recorded";
  const trustFormula = method.prefix_trust === "none" ? "wₛ = 1 (prefix attenuation disabled)" : method.prefix_trust === "raw" ? "wₛ = 1 / (1 + Σₖ<ₛ dₖ)" : "wₛ = 1 / (1 + Σₖ<ₛ max(0, dₖ − b))";
  return `<section class="panel"><h2>Why assistant turn ${sel.selected_turn + 1} was selected</h2><p>${escapeHTML(rule)}</p>
    <div class="row">${badge(`Selected: assistant turn ${sel.selected_turn+1}`,"teacher")}${badge(`FutureBridge: assistant turn ${sel.futurebridge_turn+1}`)}${badge(sel.differs_from_futurebridge ? "Different selections" : "Same selection")}${badge(`Mode: ${mode}`)}</div>
    <p class="small muted" style="margin-top:12px">Eligible turns: ${sel.candidate_turns.map(i => `Assistant turn ${i+1}`).join(", ")}. Baseline floor b = ${num(floor)}. Estimator: ${escapeHTML(estimator)}. Prompt and tool-observation tokens are excluded.</p>
    <div class="formula">${escapeHTML(divergenceFormula)}
δₛ = max(0, dₛ − dₛ₋₁), with the pre-first-turn boundary d₀ = b
${escapeHTML(trustFormula)}
σₛ = wₛ × δₛ; select argmax over eligible turns
FutureBridge comparison: argmax dₛ over eligible turns</div>
    <p class="small muted" style="margin-top:9px">These are saved measurements on the original student trajectory, not a divergence score for the teacher replacement. This run uses ${method.use_candidate_baseline_floor === true ? "the minimum eligible divergence as b when there are at least two eligible turns" : method.use_candidate_baseline_floor === false ? "a zero baseline floor" : "the recorded baseline floor"}, with prefix trust ${escapeHTML(method.prefix_trust || "not recorded")}. A divergence spike is a selection signal, not proof of the cause of failure.</p></section>
    <p class="small muted">The saved “FutureBridge” comparison is a maximum-d ablation using this run's estimator, aggregation, and eligible turns. It is not a full reproduction: <a href="https://arxiv.org/html/2608.01953v2#S3.SS2" target="_blank" rel="noopener noreferrer">the paper</a> uses signed token log-ratios, a different eligible set, and paired future validation.</p>
    <section class="panel"><h3>Drift and selection score</h3>${curveControls("drift",["d","delta","sigma","w","cumulative_prior_d"])}<div id="chart-drift">${chartSVG({...sel,cumulative_prior_d:metrics.map(m=>m.cumulative_prior_d)},false,"drift",["d","delta","sigma","w","cumulative_prior_d"])}</div>
      <div class="scroll-table"><table id="metrics-table"><thead><tr><th>Original turn</th><th>Eligible</th><th>d think</th><th>d action</th><th>d all</th><th>${balanced ? "d balanced" : "Turn d"}</th><th>Drift δ</th><th>Prior ${method.prefix_trust === "excess" ? "excess" : "divergence"}</th><th>Trust w</th><th>Score σ</th><th>Think / action tokens</th></tr></thead><tbody>${metrics.map(m => `<tr data-turn="${m.turn}" class="${m.turn === sel.selected_turn ? "chosen" : ""} ${m.turn === state.turn ? "inspected" : ""}"><td><button data-turn="${m.turn}" class="turn-button">Assistant turn ${m.turn+1}${m.turn === sel.selected_turn ? " · selected" : ""}${m.turn === sel.futurebridge_turn ? " · FutureBridge" : ""}</button></td><td>${m.is_candidate ? "Yes" : "No"}</td><td>${num(m.d_think)}</td><td>${num(m.d_action)}</td><td>${num(m.d_all)}</td><td>${num(m.d_s)}</td><td>${num(m.delta_s)}</td><td>${num(m.cumulative_prior_d)}</td><td>${num(m.w_s)}</td><td><strong>${num(m.sigma_s)}</strong></td><td>${m.think_tokens ?? "—"} / ${m.action_tokens ?? "—"}</td></tr>`).join("")}</tbody></table></div></section>
    ${sel.d_think?.length ? `<details class="panel"><summary>Reasoning vs action divergence</summary>${curveControls("segments",["d_think","d_action","d_all","d"])}<div id="chart-segments">${chartSVG(sel,true,"segments")}</div></details>` : ""}
    ${aggregationExample(sel)}
    <section class="panel"><h2>Offline selector comparison</h2><p class="small muted">Change the rule on the saved original trajectory. This estimates a steering boundary, with no new generations or hypothetical rescue judgments. The same controls apply to the run-level comparison below. Estimator: ${escapeHTML(estimator)}; original eligible turns remain fixed.</p>${replayControls()}<div id="replay-output">${replayQuestion()}</div>${weightSweep(sel)}</section>
    ${runAnalysisPanel()}${cumulativePanel()}${klLesson()}
    <section class="panel"><div class="row between"><h3>Inspect original assistant turn ${state.turn+1}</h3><button id="compare-turn">Show in trajectory comparison</button></div><p class="small muted">Choose a turn in the chart or table. Token colors use the saved estimator and include only generated assistant tokens.</p>
      ${d.original_turns.find(t => t.turn === state.turn) ? turnCard(d.original_turns.find(t => t.turn === state.turn)) : ""}
      <button id="load-tokens">Load token divergence heatmap for assistant turn ${state.turn+1}</button><div id="token-view"></div></section>`;
}
const methodLabels = {selection_method:"Steering selector",estimator:"Token divergence estimator",turn_aggregation:"Turn divergence aggregation",think_weight:"Reasoning weight (balanced aggregation)",use_candidate_baseline_floor:"Minimum-candidate baseline floor",prefix_trust:"Prefix trust",teacher_thinking_enabled:"Teacher thinking enabled",strip_teacher_reasoning_for_student:"Strip teacher reasoning from student input",thinking_fallback:"Thinking fallback",continuations:"Student continuations per intervention",acceptance_threshold:"Acceptance threshold"};
function settingValue(value) { return value == null ? "Not recorded" : typeof value === "boolean" ? (value ? "Yes" : "No") : pretty(value); }
function methodologyRows(method) {
  return Object.entries(methodLabels).map(([key,title]) => `<tr><th>${title}</th><td>${escapeHTML(settingValue(method?.[key]))}${method?.inferred_legacy_fields?.includes(key) ? ' <span class="muted small">(inferred from saved source/measurements)</span>' : ""}</td></tr>`).join("");
}
function metadataPanel(experiment) {
  const meta = experiment.metadata;
  if (!meta) return "";
  const config = experiment.configs.steering;
  const stages = Object.entries(meta.stages).map(([stage,info]) => `<details><summary>${escapeHTML(stage)} · ${escapeHTML(info.experiment)} · Git ${escapeHTML(info.git?.commit?.slice(0,12) || "unknown")}${info.git?.dirty === true ? " · uncommitted changes were present" : ""}</summary>
    <p class="small code-hash"><strong>Git commit:</strong> ${escapeHTML(info.git?.commit || "Not recorded")}<br><strong>Saved source fingerprint:</strong> ${escapeHTML(info.code_hash)}</p>
    <p class="small muted">${info.git?.dirty ? "The commit alone does not reproduce the run. Use the archived sources and configuration." : "The saved implementation and configuration identify the code used for this stage."} ${info.has_full_code_archive ? "A full runtime/dependency snapshot is available." : "This legacy archive contains the source files saved by the original runner."}</p>
    <a href="${escapeHTML(apiURL('/api/code',{stage}))}" download>Download ${escapeHTML(stage)} code and configuration</a>${disclosure("Per-file source hashes",info.source_sha256)}</details>`).join("");
  const counts = meta.teacher_counts;
  return `<section class="panel"><h2>Experiment methodology</h2><table class="method-table"><tbody>${methodologyRows(meta.methodology)}</tbody></table>
    ${config ? `${disclosure("Teacher system instructions",config.teacher?.system_prompt)}${disclosure("Student system instructions",config.inference?.system_prompt)}` : ""}</section>
    ${meta.teacher_audit.length ? `<section class="panel"><h3>Teacher reasoning audit</h3><p>${counts.nonempty_reasoning}/${counts.interventions} interventions generated nonempty reasoning; ${counts.reasoning_passed_to_student} passed reasoning to the student. ${counts.fallbacks} used a thinking fallback.</p><p class="small muted">Enabled thinking and nonempty generated reasoning are separate measurements. Tag tokens around an empty scratchpad do not count as reasoning text.</p>
      <div class="scroll-table"><table><thead><tr><th>Question</th><th>Thinking requested</th><th>Reasoning characters</th><th>Present in student input</th><th>Fallback</th></tr></thead><tbody>${meta.teacher_audit.map(r => `<tr><td>${escapeHTML(r.question_id)} · attempt ${r.attempt+1}</td><td>${settingValue(r.requested)}</td><td>${r.reasoning_characters}</td><td>${r.passed_to_student ? "Yes" : "No"}</td><td>${r.fallback_used ? "Yes" : "No"}</td></tr>`).join("")}</tbody></table></div></section>` : ""}
    <section class="panel"><h3>Code provenance</h3>${stages}</section>`;
}
async function showComparison(left=null,right=null) {
  if (!state.runs.length) return;
  state.view = "comparison";
  $("#stats").hidden = true;
  ++state.request; ++state.experimentRequest; ++state.tokenRequest;
  const request = ++state.comparisonRequest;
  left = state.runs.some(r=>r.id === left) ? left : state.experiment?.id || state.runs[0].id;
  right = state.runs.some(r=>r.id === right) ? right : state.runs.find(r=>r.id !== left)?.id || left;
  $("#compare-runs").setAttribute("aria-pressed","true");
  $("#detail").innerHTML = '<p class="empty">Comparing saved run configurations, code snapshots, and matching trajectories…</p>';
  history.replaceState(null,"",`#${new URLSearchParams({view:"comparison",left,right})}`);
  try {
    const data = await getJSON(`/api/compare?${new URLSearchParams({left,right})}`);
    if (request !== state.comparisonRequest || state.view !== "comparison") return;
    state.comparison = data;
    renderComparison();
  } catch(error) { if(request === state.comparisonRequest) $("#detail").innerHTML = notice(error.message); }
}
function renderComparison() {
  const data = state.comparison, a = data.left, b = data.right;
  const picker = (id,value) => `<label for="${id}">${id === "compare-left" ? "First experiment" : "Second experiment"}<select id="${id}">${state.runs.map(r=>`<option value="${escapeHTML(r.id)}" ${r.id === value ? "selected" : ""}>${escapeHTML(r.id)}</option>`).join("")}</select></label>`;
  const metrics = [
    ["Question attempts",e=>e.questions.length],
    ["Dataset",e=>`${e.configs.baseline.data.name} · ${e.configs.baseline.data.split}`],
    ["Student model",e=>e.configs.baseline.models.student],
    ["Teacher model",e=>e.configs.steering?.teacher?.model || "—"],
    ["Baseline judge passes",e=>`${e.counts.baseline_pass || 0}/${e.questions.length}`],
    ["Accepted interventions",e=>e.summaries.steering ? `${e.summaries.steering.accepted_candidates}/${e.summaries.steering.failed_trajectories_total}` : "—"],
    ["Completed steering candidates",e=>e.summaries.steering?.completed_candidates ?? "—"],
    ["Correct continuations",e=>`${e.metadata.teacher_counts.correct_continuations ?? 0}/${e.metadata.teacher_counts.total_continuations ?? 0}`],
    ["Teacher generated reasoning",e=>`${e.metadata.teacher_counts.nonempty_reasoning ?? 0}/${e.metadata.teacher_counts.interventions ?? 0}`],
    ["Reasoning passed to student",e=>e.metadata.teacher_counts.reasoning_passed_to_student ?? "—"],
    ["Collection experiment name",e=>e.configs.steering?.experiment || e.configs.baseline.experiment],
    ["Code commit",e=>e.metadata.stages.steering?.git?.commit || e.metadata.stages.baseline?.git?.commit || "Not recorded"],
    ["Uncommitted changes",e=>settingValue((e.metadata.stages.steering || e.metadata.stages.baseline).git?.dirty)],
    ["Saved source fingerprint",e=>(e.metadata.stages.steering || e.metadata.stages.baseline).code_hash],
  ];
  const pairedCell = (q,run) => `<button data-open-run="${escapeHTML(run)}" data-open-question="${escapeHTML(q.id)}" data-open-attempt="${q.attempt}">${escapeHTML(labels[q.outcome])}</button><div class="small muted">${q.selected_turn != null ? `Teacher at assistant turn ${q.selected_turn}` : "No intervention"}${q.total_continuations != null ? ` · ${q.successful_continuations}/${q.total_continuations} correct` : ""}</div>`;
  $("#detail").innerHTML = `<h2>Run comparison</h2><div class="comparison-controls">${picker("compare-left",a.id)}${picker("compare-right",b.id)}</div>
    <p class="small muted">Run settings, code, and metrics are read from their saved artifacts. Equal question counts alone do not establish a matched experiment.</p>
    ${data.warnings.map(notice).join("")}${data.same_baseline ? '<p class="tag pass">Matched question cohort and identical original trajectory snapshots</p>' : ""}
    <section class="panel"><h3>Recorded steering positions side by side</h3><div class="comparison"><div><h4>${escapeHTML(a.id)}</h4>${positionSummary(a.metadata.selection_records || [])}</div><div><h4>${escapeHTML(b.id)}</h4>${positionSummary(b.metadata.selection_records || [])}</div></div></section>
    <section class="panel"><div class="scroll-table"><table class="run-comparison-table"><thead><tr><th>Measure</th><th>${escapeHTML(a.id)}</th><th>${escapeHTML(b.id)}</th></tr></thead><tbody>
      ${metrics.map(([title,get])=>`<tr><th>${title}</th><td class="code-hash">${escapeHTML(get(a))}</td><td class="code-hash">${escapeHTML(get(b))}</td></tr>`).join("")}
      ${Object.entries(methodLabels).map(([key,title])=>`<tr><th>${title}</th><td>${escapeHTML(settingValue(a.metadata.methodology?.[key]))}</td><td>${escapeHTML(settingValue(b.metadata.methodology?.[key]))}</td></tr>`).join("")}
    </tbody></table></div><p class="small muted">Accepted interventions are candidate-level results; continuation verdicts are reported separately. These are collection/adaptation results on the benchmark, not held-out trained-model accuracy. Legacy missing settings are inferred from archived sources/measurements where available; see each run's Artifacts & settings.</p></section>
    <details class="panel"><summary>Configuration differences · ${data.differences.length} settings</summary><div class="scroll-table"><table class="run-comparison-table"><thead><tr><th>Setting</th><th>First experiment</th><th>Second experiment</th></tr></thead><tbody>${data.differences.map(d=>`<tr><th>${escapeHTML(d.setting)}</th><td><pre>${escapeHTML(settingValue(d.left))}</pre></td><td><pre>${escapeHTML(settingValue(d.right))}</pre></td></tr>`).join("")}</tbody></table></div></details>
    <section class="panel"><h3>Shared question attempts · ${data.paired.length}</h3><div class="scroll-table"><table class="run-comparison-table"><thead><tr><th>Question / original snapshot</th><th>First experiment</th><th>Second experiment</th></tr></thead><tbody>${data.paired.map(p=>`<tr><td><strong>${escapeHTML(p.question_id)}</strong> · attempt ${p.attempt+1}<div class="small muted">${p.same_task ? "Same question record" : "Question record differs"} · ${p.same_baseline_episode ? "same original trajectory" : "original trajectories differ / unverified"}</div></td><td>${pairedCell(p.left,a.id)}</td><td>${pairedCell(p.right,b.id)}</td></tr>`).join("")}</tbody></table></div></section>`;
}
function renderArtifacts() {
  const d = state.data, experiment = state.experiment;
  const links = Object.entries(d.files).filter(([,p]) => p).map(([kind,p]) => `<div><a href="${escapeHTML(apiURL("/api/artifact", {...questionParams(),kind}))}" download>${escapeHTML(kind)} JSON</a><div class="mono small muted">${escapeHTML(p)}</div></div>`).join("");
  const refs = (d.task.wiki_links || []).map(url => {
    try { const parsed = new URL(url); if (!["http:","https:"].includes(parsed.protocol)) return escapeHTML(url); }
    catch { return escapeHTML(url); }
    return `<a href="${escapeHTML(url)}" target="_blank" rel="noopener noreferrer">${escapeHTML(url)}</a>`;
  }).join("<br>");
  return `${metadataPanel(experiment)}<section class="panel"><h2>Reading the transcript</h2>${transcriptIntro()}</section>
    <section class="panel"><h2>Artifact provenance</h2><p class="small muted">Downloads contain the complete saved JSON, including prompts, token IDs, log probabilities, tool observations, and judge requests. The explorer does not modify these files.</p><div class="downloads">${links}</div>${disclosure("Linked run folders",experiment.paths,true)}${disclosure("Original task record",d.task)}${refs ? `<details><summary>Dataset reference pages</summary>${refs}</details>` : ""}</section>
    <section class="panel"><h3>Context and grading</h3>${disclosure("Original system and user messages",d.initial_messages)}${d.teacher_prompt ? rawDisclosure("Exact teacher request prompt",d.teacher_prompt) : ""}${d.passed_teacher_message ? disclosure("Teacher message in the student's spliced history",d.passed_teacher_message) : ""}${d.grade ? disclosure("Original judge record",d.grade) : ""}${d.continuations.map(c => disclosure(`Continuation ${c.index+1} judge record`,c.grade)).join("")}${d.validation ? disclosure("Saved validation",d.validation) : ""}</section>
    ${Object.entries(experiment.configs).map(([stage,config]) => `<section class="panel"><h3>${escapeHTML(stage)} settings</h3>${disclosure("Saved configuration",config)}${disclosure("Saved summary",experiment.summaries[stage],true)}</section>`).join("")}`;
}

async function loadTokens() {
  const request = ++state.tokenRequest;
  const target = $("#token-view");
  target.innerHTML = '<p class="muted">Reading saved token scores…</p>';
  try {
    const data = await getJSON(apiURL("/api/tokens", {...questionParams(),turn:state.turn}));
    if (request !== state.tokenRequest || !target.isConnected) return;
    let cumulative=0, complete=true;
    const thinkEnd=data.tokens.findIndex(t=>t.id === 151668);
    for (const [i,t] of data.tokens.entries()) {
      t.signed_gap=typeof t.student_logprob === "number" && typeof t.teacher_logprob === "number" ? t.student_logprob-t.teacher_logprob : null;
      t.segment=thinkEnd < 0 ? "segment not demarcated" : i <= thinkEnd ? "thinking (including closing tag)" : "action / answer";
      complete &&= typeof t.divergence === "number";
      if (complete) cumulative+=t.divergence;
      t.cumulative_score=complete ? cumulative : null;
    }
    const values = data.tokens.map(t => t.divergence).filter(v => v != null).sort((a,b)=>a-b);
    if (!data.tokens.length) { target.innerHTML = notice("No per-token log probabilities were saved for this turn."); return; }
    // Clip only the color scale at the 95th percentile. Tooltips retain the exact
    // values, so extreme k3 outliers do not make every other token invisible.
    const cap = values.length ? Math.max(values[Math.floor((values.length-1)*.95)],.000001) : 1;
    target.innerHTML = `<p class="small muted" style="margin-top:12px">${data.tokens.length.toLocaleString()} tokens · color scale 0 → ${num(cap)} (95th percentile; larger values saturate). Hover or click a token for its exact scores.${!values.length ? " No teacher divergence was saved for this turn." : ""}</p><div class="token-info" id="token-info">Hover or click a token to inspect it.</div><div class="token-text">${data.tokens.map((t,i) => `<span data-token="${i}" style="background:rgba(216,137,38,${t.divergence == null ? 0 : Math.min(1,t.divergence/cap)*.7})" title="Token ${i+1} · d=${num(t.divergence)} · student log p=${num(t.student_logprob)} · teacher log p=${num(t.teacher_logprob)}">${escapeHTML(t.text)}</span>`).join("")}</div>`;
    const inspect = event => {
      const element = event.target.closest("[data-token]"); if (!element) return;
      const i = Number(element.dataset.token), t = data.tokens[i];
      $("#token-info").textContent = `Token ${i+1} · ID ${t.id ?? "—"} · ${JSON.stringify(t.text)} · ${t.segment} · saved score ${t.divergence ?? "—"} · signed k1 ${t.signed_gap ?? "—"} · cumulative saved score through token ${t.cumulative_score ?? "—"} · student log p ${t.student_logprob ?? "—"} (p=${t.student_logprob == null ? "—" : Math.exp(t.student_logprob).toExponential(4)}) · teacher log p ${t.teacher_logprob ?? "—"} (p=${t.teacher_logprob == null ? "—" : Math.exp(t.teacher_logprob).toExponential(4)})`;
    };
    target.onmouseover = inspect; target.onclick = inspect;
  } catch (error) { if (target.isConnected) target.innerHTML = notice(error.message); }
}
function inspectTurn(turn) {
  ++state.tokenRequest;
  state.turn = turn;
  if (state.tab === "selection") renderDetail();
  else {
    document.querySelectorAll("[data-turn-card]").forEach(el => {
      el.classList.toggle("focused", Number(el.dataset.turnCard) === turn);
      if (Number(el.dataset.turnCard) === turn) {
        const prefix = el.closest("#shared-prefix"); if (prefix?.tagName === "DETAILS") prefix.open = true;
      }
    });
    document.querySelectorAll(".turn-button[data-turn]").forEach(el => el.classList.toggle("inspected", Number(el.dataset.turn) === turn));
    document.querySelector(`[data-turn-card="${turn}"]`)?.scrollIntoView({behavior:"smooth",block:"center"});
  }
}

function updateAnalysisChart(id) {
  const sel=state.data?.selection;
  if (!sel) return;
  if (id === "saved-replay" || id === "custom-replay") {
    const proposed=replaySelection(sel,state.replay),domain=replayChartDomain(sel,proposed);
    for (const [chart,data] of [["saved-replay",sel],["custom-replay",proposed]]) {
      const target=$("#chart-"+chart); if(target) target.innerHTML=chartSVG(data,false,chart,null,domain);
    }
    return;
  }
  let data=sel, segment=false, keys=null;
  if (id === "drift") { data={...sel,cumulative_prior_d:(sel.per_turn_metrics || []).map(m=>m.cumulative_prior_d)}; keys=["d","delta","sigma","w","cumulative_prior_d"]; }
  if (id === "segments") segment=true;
  if (id === "custom-replay") data=replaySelection(sel,state.replay);
  if (id === "cumulative") {
    keys=["through_token_score_mean","through_signed_gap_mean","through_token_score_sum","through_turn_d_sum"];
    data={...sel,baseline_floor:null}; keys.forEach(key=>data[key]=(state.data.divergence_diagnostics || []).map(r=>r[key] ?? null));
  }
  const target=$("#chart-"+id);
  if (target) target.innerHTML=chartSVG(data,segment,id,keys);
}
function updateReplayOutput() {
  if ($("#selector-controls")) $("#selector-controls").outerHTML=replayControls();
  if ($("#replay-output")) $("#replay-output").innerHTML=replayQuestion();
  if ($("#run-analysis-output")) $("#run-analysis-output").innerHTML=runAnalysisOutput();
}
function downloadSelectionAnalysis() {
  const payload={run:state.experiment.id,cohort:state.cohort,settings:state.replay,
    interpretation:"Hypothetical boundaries on saved original trajectories. No counterfactual rescue outcomes have been measured.",
    records:cohortRecords().map(r=>({question_id:r.question_id,attempt:r.attempt,
      recorded:{selected_turn:r.selection.selected_turn,status:r.status,validation:r.validation},
      hypothetical:replaySelection(r.selection,state.replay),hypothetical_validation:null}))};
  const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:"application/json"}));
  const link=document.createElement("a"); link.href=url; link.download="selection-analysis.json"; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

$("#refresh").addEventListener("click", refreshRuns);
$("#compare-runs").addEventListener("click", () => state.view === "comparison" ? (state.current ? loadQuestion(state.current) : loadExperiment($("#run-select").value)) : showComparison());
$("#run-select").addEventListener("change", event => loadExperiment(event.target.value));
for (const id of ["dataset-filter","student-filter"]) $(`#${id}`).addEventListener("change", () => filterRuns(state.experiment?.id).catch(showError));
for (const id of ["search","outcome-filter"]) $(`#${id}`).addEventListener("input", renderQuestions);
$("#questions").addEventListener("click", event => {
  const button = event.target.closest("[data-question]"); if (!button) return;
  const q = state.experiment.questions.find(q => q.id === button.dataset.question && q.attempt === Number(button.dataset.attempt));
  loadQuestion(q);
});
$("#detail").addEventListener("change", event => {
  if (event.target.dataset.curve) { state.curves[event.target.dataset.curve+":"+event.target.dataset.key]=event.target.checked; updateAnalysisChart(event.target.dataset.curve); return; }
  if (event.target.dataset.scale) { state.scales[event.target.dataset.scale]=event.target.value; updateAnalysisChart(event.target.dataset.scale); return; }
  if (event.target.dataset.replay) {
    const key=event.target.dataset.replay;
    let value=event.target.value;
    if (key === "think_weight") { value=Number(value); if (!Number.isFinite(value) || value<0 || value>1 || event.target.value === "") { event.target.value=state.replay.think_weight; return; } }
    if (key === "use_candidate_baseline_floor") value=value === "true";
    state.replay[key]=value; updateReplayOutput(); return;
  }
  if (event.target.id === "analysis-cohort") { state.cohort=event.target.value; $("#run-analysis-output").innerHTML=runAnalysisOutput(); return; }
  if (event.target.dataset.toy) { state.toy[event.target.dataset.toy]=Number(event.target.value); $("#kl-toy").innerHTML=klToy(); return; }
  if (["compare-left","compare-right"].includes(event.target.id)) showComparison($("#compare-left").value,$("#compare-right").value);
  if (event.target.id === "retry-select") loadQuestion(state.current, event.target.value);
});
$("#detail").addEventListener("click", event => {
  const example=event.target.closest("[data-analysis-question]");
  if (example) { const q=state.experiment.questions.find(q=>q.id === example.dataset.analysisQuestion && q.attempt === Number(example.dataset.attempt)); if(q) loadQuestion(q); return; }
  if (event.target.id === "reset-replay") { state.replay=replaySettings(); updateReplayOutput(); return; }
  if (event.target.id === "download-selection-analysis") { downloadSelectionAnalysis(); return; }
  const linked = event.target.closest("[data-open-run]");
  if(linked) {
    $("#dataset-filter").value = ""; $("#student-filter").value = ""; $("#search").value = ""; $("#outcome-filter").value = "";
    state.tab = "trajectories";
    filterRuns(linked.dataset.openRun,new URLSearchParams({question:linked.dataset.openQuestion,attempt:linked.dataset.openAttempt})).catch(showError);
    return;
  }
  const tab = event.target.closest("[data-tab]");
  if (tab) { ++state.tokenRequest; state.tab = tab.dataset.tab; renderDetail(); saveLocation(); return; }
  const continuation = event.target.closest("[data-continuation]");
  if (continuation) { state.continuation = Number(continuation.dataset.continuation); renderDetail(); return; }
  const turn = event.target.closest("[data-turn]");
  if (turn) { inspectTurn(Number(turn.dataset.turn)); return; }
  if (event.target.id === "load-tokens") loadTokens();
  if (event.target.id === "compare-turn") {
    state.tab = "trajectories"; renderDetail(); saveLocation(); inspectTurn(state.turn);
  }
});
refreshRuns();
