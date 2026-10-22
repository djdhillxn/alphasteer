/* Saved artifacts are untrusted text. Escape every value before inserting HTML;
   model output, observations, and reference answers are never interpreted as markup. */
"use strict";
const $ = (selector) => document.querySelector(selector);
const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pretty = value => typeof value === "string" ? value : JSON.stringify(value, null, 2);
const num = value => value == null ? "—" : Number(value).toFixed(4);
const pct = value => value == null ? "—" : `${Math.round(value * 100)}%`;
const labels = {baseline_pass:"Baseline passed",accepted:"Accepted",rejected:"Rejected",baseline_fail:"Baseline failed",pending:"Incomplete",ungraded:"Ungraded"};
const state = {runs:[], experiment:null, current:null, data:null, tab:"trajectories", continuation:0, turn:0, request:0, experimentRequest:0, tokenRequest:0};
const colors = {d:"#176c67", sigma:"#7155a1", delta:"#bb7622", d_think:"#467cb0", d_action:"#b85c65"};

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
  const request = ++state.experimentRequest;
  ++state.request; ++state.tokenRequest;
  $("#detail").innerHTML = '<p class="empty">Loading experiment…</p>';
  try {
    const experiment = await getJSON(`/api/experiment?${new URLSearchParams({run:name})}`);
    if (request !== state.experimentRequest) return;
    state.experiment = experiment; state.current = null; state.data = null;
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
    ${t.thinking_fallback_used ? `<div class="small muted fallback-note">Thinking fallback used; the recorded raw generation is shown above.</div>` : ""}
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

function chartSVG(selection, segment=false) {
  const keys = segment ? ["d_think","d_action","d"] : ["d","delta","sigma"];
  const available = keys.filter(k => selection[k]?.length);
  if (!available.length) return '<p class="muted">No curve data saved.</p>';
  const count = selection.d.length, width = 850, height = 255, left = 58, right = 25, top = 20, bottom = 42;
  const maxValue = Math.max(...available.flatMap(k => selection[k]).filter(Number.isFinite), .001) * 1.12;
  const x = i => count === 1 ? width / 2 : left + i * (width-left-right) / (count-1);
  const y = value => height-bottom - value/maxValue * (height-top-bottom);
  let svg = `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Recorded divergence and steering scores by original assistant turn">`;
  for (let i=0; i<=4; i++) {
    const value = maxValue*i/4, pos = y(value);
    svg += `<line x1="${left}" x2="${width-right}" y1="${pos}" y2="${pos}" stroke="#e6eaed"/><text x="${left-8}" y="${pos+4}" text-anchor="end">${value.toFixed(3)}</text>`;
  }
  svg += `<line x1="${x(selection.selected_turn)}" x2="${x(selection.selected_turn)}" y1="${top}" y2="${height-bottom}" stroke="#7155a1" stroke-dasharray="4 4"/>`;
  if (!segment && selection.baseline_floor != null) svg += `<line x1="${left}" x2="${width-right}" y1="${y(selection.baseline_floor)}" y2="${y(selection.baseline_floor)}" stroke="#8b969e" stroke-dasharray="2 5"/>`;
  for (const key of available) {
    const points = selection[key].map((value,i) => `${x(i)},${y(value)}`).join(" ");
    svg += `<polyline points="${points}" fill="none" stroke="${colors[key]}" stroke-width="2"/>`;
    selection[key].forEach((value,i) => { svg += `<circle data-turn="${i}" cx="${x(i)}" cy="${y(value)}" r="${i === state.turn ? 6 : 4}" fill="${colors[key]}"><title>Assistant turn ${i+1} · ${key} = ${num(value)}</title></circle>`; });
  }
  for (let i=0; i<count; i++) svg += `<g data-turn="${i}"><rect x="${x(i)-21}" y="${height-bottom+5}" width="42" height="28" fill="transparent"/><text x="${x(i)}" y="${height-bottom+25}" text-anchor="middle">Turn ${i+1}</text></g>`;
  return svg + "</svg>";
}
function renderSelection() {
  const d = state.data, sel = d.selection;
  if (!sel) return `<p class="empty">No selection metrics are saved for this trajectory.${d.grade?.verdict?.correct === true ? " Baseline passes do not enter the steering pipeline." : ""}</p>`;
  const metrics = sel.per_turn_metrics || sel.d.map((value,i) => ({turn:i,d_s:value,delta_s:sel.delta[i],w_s:sel.w[i],sigma_s:sel.sigma[i],is_candidate:sel.candidate_turns.includes(i),d_think:sel.d_think?.[i],d_action:sel.d_action?.[i],d_all:sel.d_all?.[i]}));
  const mode = sel.selection_mode;
  const rule = mode === "futurebridge_max" ? "This run selects the largest raw turn divergence (FutureBridge mode)." : mode === "fallback_max_divergence" ? "All eligible drift scores are zero; this run falls back to the largest raw divergence." : "This run selects the eligible turn with the largest drift-onset score σ. Ties go to the first eligible turn in the saved candidate order.";
  const floor = sel.baseline_floor ?? 0;
  const estimator = state.experiment.configs.steering?.steering?.estimator || "not recorded";
  const balanced = sel.d_think?.length;
  return `<section class="panel"><h2>Why assistant turn ${sel.selected_turn + 1} was selected</h2><p>${escapeHTML(rule)}</p>
    <div class="row">${badge(`Selected: assistant turn ${sel.selected_turn+1}`,"teacher")}${badge(`FutureBridge: assistant turn ${sel.futurebridge_turn+1}`)}${badge(sel.differs_from_futurebridge ? "Different selections" : "Same selection")}${badge(`Mode: ${mode}`)}</div>
    <p class="small muted" style="margin-top:12px">Eligible turns: ${sel.candidate_turns.map(i => `Assistant turn ${i+1}`).join(", ")}. Baseline floor b = ${num(floor)}. Estimator: ${escapeHTML(estimator)}. Prompt and tool-observation tokens are excluded.</p>
    <div class="formula">${balanced ? "dₛ = 0.5 × d_think + 0.5 × d_action (when both segments exist; otherwise use the available segment)" : "dₛ = saved mean divergence over the assistant turn"}
δₛ = max(0, dₛ − dₛ₋₁), with the pre-first-turn boundary d₀ = b
wₛ = 1 / (1 + Σₖ&lt;ₛ max(0, dₖ − b))
σₛ = wₛ × δₛ; select argmax over eligible turns
FutureBridge comparison: argmax dₛ over eligible turns</div>
    <p class="small muted" style="margin-top:9px">These are saved measurements on the original student trajectory, not a divergence score for the teacher replacement. The current selector uses the minimum eligible divergence as b when at least two turns are eligible; older runs may use b = 0. A divergence spike is a selection signal, not proof of the cause of failure.</p></section>
    <section class="panel"><h3>Drift and selection score</h3><div class="chart-legend">${[["d","Turn divergence d"],["delta","Positive drift δ"],["sigma","Selection score σ"]].map(([key,label]) => `<span><span class="dot" style="background:${colors[key]}"></span>${label}</span>`).join("")}<span>Dashed: selected turn / baseline floor</span></div>${chartSVG(sel)}
      <div class="scroll-table"><table id="metrics-table"><thead><tr><th>Original turn</th><th>Eligible</th><th>d think</th><th>d action</th><th>d all</th><th>${balanced ? "d balanced" : "Turn d"}</th><th>Drift δ</th><th>Prior excess</th><th>Trust w</th><th>Score σ</th><th>Think / action tokens</th></tr></thead><tbody>${metrics.map(m => `<tr data-turn="${m.turn}" class="${m.turn === sel.selected_turn ? "chosen" : ""} ${m.turn === state.turn ? "inspected" : ""}"><td><button data-turn="${m.turn}" class="turn-button">Assistant turn ${m.turn+1}${m.turn === sel.selected_turn ? " · selected" : ""}${m.turn === sel.futurebridge_turn ? " · FutureBridge" : ""}</button></td><td>${m.is_candidate ? "Yes" : "No"}</td><td>${num(m.d_think)}</td><td>${num(m.d_action)}</td><td>${num(m.d_all)}</td><td>${num(m.d_s)}</td><td>${num(m.delta_s)}</td><td>${num(m.cumulative_prior_d)}</td><td>${num(m.w_s)}</td><td><strong>${num(m.sigma_s)}</strong></td><td>${m.think_tokens ?? "—"} / ${m.action_tokens ?? "—"}</td></tr>`).join("")}</tbody></table></div></section>
    ${balanced ? `<details class="panel"><summary>Reasoning vs action divergence</summary><div class="chart-legend">${[["d_think","Reasoning"],["d_action","Action"],["d","Balanced"]].map(([key,label]) => `<span><span class="dot" style="background:${colors[key]}"></span>${label}</span>`).join("")}</div>${chartSVG(sel,true)}</details>` : ""}
    <section class="panel"><div class="row between"><h3>Inspect original assistant turn ${state.turn+1}</h3><button id="compare-turn">Show in trajectory comparison</button></div><p class="small muted">Choose a turn in the chart or table. Token colors use the saved estimator and include only generated assistant tokens.</p>
      ${d.original_turns.find(t => t.turn === state.turn) ? turnCard(d.original_turns.find(t => t.turn === state.turn)) : ""}
      <button id="load-tokens">Load token divergence heatmap for assistant turn ${state.turn+1}</button><div id="token-view"></div></section>`;
}
function renderArtifacts() {
  const d = state.data, experiment = state.experiment;
  const links = Object.entries(d.files).filter(([,p]) => p).map(([kind,p]) => `<div><a href="${escapeHTML(apiURL("/api/artifact", {...questionParams(),kind}))}" download>${escapeHTML(kind)} JSON</a><div class="mono small muted">${escapeHTML(p)}</div></div>`).join("");
  const refs = (d.task.wiki_links || []).map(url => {
    try { const parsed = new URL(url); if (!["http:","https:"].includes(parsed.protocol)) return escapeHTML(url); }
    catch { return escapeHTML(url); }
    return `<a href="${escapeHTML(url)}" target="_blank" rel="noopener noreferrer">${escapeHTML(url)}</a>`;
  }).join("<br>");
  return `<section class="panel"><h2>Reading the transcript</h2>${transcriptIntro()}</section>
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
    const values = data.tokens.map(t => t.divergence).filter(v => v != null).sort((a,b)=>a-b);
    if (!data.tokens.length) { target.innerHTML = notice("No per-token log probabilities were saved for this turn."); return; }
    // Clip only the color scale at the 95th percentile. Tooltips retain the exact
    // values, so extreme k3 outliers do not make every other token invisible.
    const cap = values.length ? Math.max(values[Math.floor((values.length-1)*.95)],.000001) : 1;
    target.innerHTML = `<p class="small muted" style="margin-top:12px">${data.tokens.length.toLocaleString()} tokens · color scale 0 → ${num(cap)} (95th percentile; larger values saturate). Hover or click a token for its exact scores.${!values.length ? " No teacher divergence was saved for this turn." : ""}</p><div class="token-info" id="token-info">Hover or click a token to inspect it.</div><div class="token-text">${data.tokens.map((t,i) => `<span data-token="${i}" style="background:rgba(216,137,38,${t.divergence == null ? 0 : Math.min(1,t.divergence/cap)*.7})" title="Token ${i+1} · d=${num(t.divergence)} · student log p=${num(t.student_logprob)} · teacher log p=${num(t.teacher_logprob)}">${escapeHTML(t.text)}</span>`).join("")}</div>`;
    const inspect = event => {
      const element = event.target.closest("[data-token]"); if (!element) return;
      const i = Number(element.dataset.token), t = data.tokens[i];
      $("#token-info").textContent = `Token ${i+1} · ID ${t.id ?? "—"} · ${JSON.stringify(t.text)} · divergence ${t.divergence ?? "—"} · student log p ${t.student_logprob ?? "—"} · teacher log p ${t.teacher_logprob ?? "—"}`;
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

$("#refresh").addEventListener("click", refreshRuns);
$("#run-select").addEventListener("change", event => loadExperiment(event.target.value));
for (const id of ["dataset-filter","student-filter"]) $(`#${id}`).addEventListener("change", () => filterRuns(state.experiment?.id).catch(showError));
for (const id of ["search","outcome-filter"]) $(`#${id}`).addEventListener("input", renderQuestions);
$("#questions").addEventListener("click", event => {
  const button = event.target.closest("[data-question]"); if (!button) return;
  const q = state.experiment.questions.find(q => q.id === button.dataset.question && q.attempt === Number(button.dataset.attempt));
  loadQuestion(q);
});
$("#detail").addEventListener("change", event => {
  if (event.target.id === "retry-select") loadQuestion(state.current, event.target.value);
});
$("#detail").addEventListener("click", event => {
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
