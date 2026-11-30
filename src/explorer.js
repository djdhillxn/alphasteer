/* Saved artifacts are untrusted text: escape every value before inserting HTML. */
"use strict";
const $ = selector => document.querySelector(selector);
const escapeHTML = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pretty = value => typeof value === "string" ? value : JSON.stringify(value, null, 2);
const num = value => value == null ? "—" : Number(value).toFixed(3);
const labels = {baseline_pass:"Baseline passed", accepted:"Accepted", rejected:"Rejected", baseline_fail:"Baseline failed", pending:"Steering incomplete", ungraded:"Ungraded"};
const colors = {d:"#176c67", d_think:"#467cb0", d_action:"#b85c65", delta:"#bb7622", sigma:"#7155a1"};
const curveLabels = {d:"Turn divergence d", d_think:"Reasoning mean", d_action:"Action mean", delta:"Positive drift δ", sigma:"Selection score σ"};
const state = {runs:[], experiment:null, current:null, data:null, tab:"trajectories", continuation:0, turn:0, request:0};

const badge = (text, kind="") => `<span class="tag ${kind}">${escapeHTML(text)}</span>`;
const notice = text => `<div class="notice">${escapeHTML(text)}</div>`;
const disclosure = (title, value) => `<details><summary>${escapeHTML(title)}</summary><pre>${escapeHTML(pretty(value))}</pre></details>`;
function verdictBadge(grade) {
  const correct = grade?.verdict?.correct;
  return badge(correct === true ? "Judge: correct" : correct === false ? "Judge: incorrect" : grade?.status || "Not graded", correct === true ? "pass" : correct === false ? "fail" : "");
}
function highlightRaw(value) {
  // Color ChatML/XML tags without normalizing the recorded text.
  const text = String(value ?? ""), tags = /<\|[\w:-]+\|>|<\/?[A-Za-z][\w:-]*(?:\s[^<>]*?)?>/g;
  let html = "", end = 0;
  for (const match of text.matchAll(tags)) {
    const tag = match[0];
    const kind = tag.startsWith("<|") ? "boundary" : /^<\/?think\b/.test(tag) ? "thinking" : /^<\/?tool_call\b/.test(tag) ? "call" : /^<\/?tool_response\b/.test(tag) ? "response" : "markup";
    html += escapeHTML(text.slice(end, match.index)) + `<span class="syntax-${kind}">${escapeHTML(tag)}</span>`;
    end = match.index + tag.length;
  }
  return html + escapeHTML(text.slice(end));
}
const rawCode = (text, cls="") => `<pre class="raw-transcript ${cls}"><code>${highlightRaw(text)}</code></pre>`;
const rawDisclosure = (title, text) => `<details class="prompt"><summary>${escapeHTML(title)}</summary>${rawCode(text)}</details>`;
const params = (extra={}) => new URLSearchParams({run:state.experiment.id, question:state.current.id, attempt:state.current.attempt, ...extra});
async function getJSON(url) {
  const response = await fetch(url), data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}
function showError(error) { const el = $("#global-message"); el.hidden = false; el.className = "notice error"; el.textContent = error.message; }
function saveLocation() {
  history.replaceState(null, "", `#${new URLSearchParams({run:state.experiment.id, question:state.current.id, attempt:state.current.attempt, tab:state.tab})}`);
}

async function refreshRuns() {
  try {
    const data = await getJSON("/api/runs");
    state.runs = data.runs;
    const el = $("#global-message");
    el.hidden = !data.warnings.length; el.className = "notice"; el.textContent = data.warnings.join("\n");
    const hash = new URLSearchParams(location.hash.slice(1));
    $("#run-select").innerHTML = data.runs.map(r => `<option value="${escapeHTML(r.id)}">${escapeHTML(r.id)} · ${escapeHTML(r.stage)} · ${escapeHTML(r.dataset)}</option>`).join("");
    if (!data.runs.length) { $("#detail").innerHTML = '<p class="empty">No runs found. Put run folders under runs/ and refresh.</p>'; return; }
    const preferred = state.experiment?.id || hash.get("run");
    $("#run-select").value = data.runs.some(r => r.id === preferred) ? preferred : data.runs[0].id;
    await loadExperiment($("#run-select").value, hash);
  } catch (error) { showError(error); }
}
async function loadExperiment(name, hash=null) {
  const request = ++state.request;
  $("#detail").innerHTML = '<p class="empty">Loading run…</p>';
  try {
    const experiment = await getJSON(`/api/experiment?${new URLSearchParams({run:name})}`);
    if (request !== state.request) return;
    state.experiment = experiment;
    const c = experiment.counts, total = experiment.questions.length, steering = experiment.summaries.steering;
    $("#stats").innerHTML = [[total, "attempts"], [`${c.baseline_pass || 0}/${total}`, "baseline correct"],
      [steering ? `${steering.accepted}/${steering.failed_trajectories}` : "—", "interventions accepted"]]
      .map(([v, l]) => `<span><strong>${escapeHTML(v)}</strong> ${l}</span>`).join('<span class="separator">·</span>');
    const categories = [...new Set(experiment.questions.map(q => q.category).filter(Boolean))].sort();
    $("#category-filter").innerHTML = '<option value="">All hop depths</option>' + categories.map(c => `<option>${escapeHTML(c)}</option>`).join("");
    if (["trajectories","selection","settings"].includes(hash?.get("tab"))) state.tab = hash.get("tab");
    const q = experiment.questions.find(q => q.id === hash?.get("question") && q.attempt === Number(hash.get("attempt") || 0)) || visibleQuestions()[0];
    renderQuestions();
    if (q) await loadQuestion(q); else $("#detail").innerHTML = '<p class="empty">No questions match the filters.</p>';
  } catch (error) { if (request === state.request) showError(error); }
}
function visibleQuestions() {
  const search = $("#search").value.toLowerCase(), outcome = $("#outcome-filter").value, category = $("#category-filter").value;
  return (state.experiment?.questions || []).filter(q => (!search || `${q.id} ${q.question}`.toLowerCase().includes(search))
    && (!outcome || q.outcome === outcome) && (!category || q.category === category));
}
function renderQuestions() {
  const questions = visibleQuestions();
  $("#question-count").textContent = `${questions.length} of ${state.experiment?.questions.length || 0} question attempts`;
  $("#questions").innerHTML = questions.map(q => {
    const active = state.current?.id === q.id && state.current?.attempt === q.attempt;
    const tone = ["baseline_pass","accepted"].includes(q.outcome) ? "pass" : ["rejected","baseline_fail"].includes(q.outcome) ? "fail" : "";
    return `<button class="question ${active ? "active" : ""}" data-question="${escapeHTML(q.id)}" data-attempt="${q.attempt}">
      <span class="question-top"><strong class="mono">${escapeHTML(q.id)}</strong><span>${q.category ? badge(q.category) : ""} ${badge(labels[q.outcome], tone)}</span></span>
      <span class="question-title">${escapeHTML(q.question)}</span>
      <span class="small muted">Attempt ${q.attempt + 1}${q.selected_turn != null ? ` · teacher writes turn ${q.selected_turn + 1} of ${q.turns}` : ""}${q.total ? ` · ${q.correct}/${q.total} correct` : ""}</span></button>`;
  }).join("") || '<p class="empty">No matching questions.</p>';
}
async function loadQuestion(q) {
  const request = ++state.request;
  state.current = q; state.data = null; state.continuation = 0;
  renderQuestions();
  $("#detail").innerHTML = '<p class="empty">Reading saved trajectory…</p>';
  try {
    const data = await getJSON(`/api/trajectory?${params()}`);
    if (request !== state.request) return;
    state.data = data; state.turn = data.steered_turn ?? 0;
    renderDetail(); saveLocation();
  } catch (error) { if (request === state.request) $("#detail").innerHTML = notice(error.message); }
}

function gradeSummary(grade, status, title="Judge evaluation") {
  const correct = grade?.verdict?.correct;
  return `<div class="grade-summary ${correct === true ? "pass" : correct === false ? "fail" : ""}">
    <div class="row between"><strong>${escapeHTML(title)}</strong>${verdictBadge(grade)}</div>
    <div class="small muted">End of trajectory · ${escapeHTML(status || "incomplete")}</div>
    ${grade?.verdict?.reason ? disclosure("Judge reason", grade.verdict.reason) : ""}</div>`;
}
function turnCard(t, kind="", note="") {
  const action = t.tool_calls.length ? "Calls a tool" : t.finish_reason === "length" ? "Token limit reached" : "Final response";
  const following = (t.following_messages || []).map(m => `<article class="tool-message">
    <div class="message-head"><strong>${m.role === "tool" ? `Tool response · ${escapeHTML(m.names.join(", "))}` : `${escapeHTML(m.role)} message`}</strong>
    <span>${m.source === "saved_prompt" ? "Exact ChatML from the next request" : "Saved message content"}</span></div>${rawCode(m.raw_text, "tool-transcript")}</article>`).join("");
  return `<article class="turn ${kind} ${t.actor === "teacher" ? "teacher" : ""} ${t.turn === state.turn ? "focused" : ""}" data-turn-card="${t.turn}">
    <div class="turn-head"><div class="row between"><strong>${t.actor === "teacher" ? "Teacher" : "Student"} · Assistant turn ${t.turn + 1}</strong>${badge(note || action, t.actor === "teacher" ? "teacher" : "student")}</div>
    <div class="small muted">${escapeHTML(t.model || "")} · ${t.tokens.toLocaleString()} generated tokens${t.seconds != null ? ` · ${Number(t.seconds).toFixed(1)}s` : ""} · ${escapeHTML(t.finish_reason || "")}</div></div>
    ${rawCode((t.generation_prefix || "") + t.raw_text, "assistant-transcript")}</article>${following}`;
}
function timeline() {
  const d = state.data, selected = d.steered_turn;
  return `<nav class="timeline">${d.original_turns.map(t => `<button class="turn-button ${t.turn === selected ? "selected" : ""} ${t.turn === state.turn ? "inspected" : ""}" data-turn="${t.turn}">Turn ${t.turn + 1}${t.turn === selected ? " · teacher" : ""}</button>`).join('<span class="muted small">→</span>')}</nav>`;
}
function renderDetail() {
  const d = state.data, task = d.task, q = state.current;
  if (!task) { $("#detail").innerHTML = '<p class="empty">No saved episode for this attempt yet.</p>'; return; }
  const tabs = [["trajectories","Trajectories"],["selection","Selection & divergence"],["settings","Settings & artifacts"]];
  $("#detail").innerHTML = `${d.candidate_status && d.candidate_status !== "completed" ? notice(`Steering status: ${d.candidate_status}`) : ""}
    <section class="panel"><div class="row"><strong class="mono">${escapeHTML(d.question_id)}</strong>${badge(`Attempt ${d.attempt + 1}`)}${q.category ? badge(q.category) : ""}${badge(labels[q.outcome])}${d.baseline ? badge(d.baseline.status) : ""}</div>
      <div id="question-text">${escapeHTML(task.question)}</div>
      <div class="reference"><strong>Reference answer</strong><span class="text">${escapeHTML(pretty(task.answer))}</span></div>
      ${timeline()}</section>
    <div class="tabs" role="tablist">${tabs.map(([key, title]) => `<button role="tab" aria-selected="${state.tab === key}" data-tab="${key}">${title}</button>`).join("")}</div>
    <div id="tab-content">${state.tab === "trajectories" ? renderTrajectories() : state.tab === "selection" ? renderSelection() : renderSettings()}</div>`;
  if (state.tab === "selection" && d.selection) loadTokens();
}
function renderTrajectories() {
  const d = state.data, s = d.steered_turn;
  const context = d.initial_prompt ? rawDisclosure("Initial request · system prompt, tool definitions, question", d.initial_prompt) : "";
  if (s == null) return `${context}<section>${d.original_turns.map(t => turnCard(t)).join("")}${gradeSummary(d.grade, d.baseline?.status)}</section>`;
  const c = d.continuations[state.continuation], v = d.validation;
  const verdict = v ? `<div class="intervention-summary row">${badge(v.accepted ? "Intervention accepted" : "Intervention rejected", v.accepted ? "pass" : "fail")}<span><strong>${v.correct}/${v.total}</strong> continuations correct${v.reason ? ` · ${escapeHTML(v.reason)}` : ""}</span></div>` : "";
  return `${verdict}${context}
    <section id="shared-prefix"><h3>Shared history · ${s} assistant turn${s === 1 ? "" : "s"}</h3>${d.original_turns.filter(t => t.turn < s).map(t => turnCard(t, "", "Shared history")).join("")}</section>
    <div class="fork-label">The branches split at assistant turn ${s + 1}</div>
    <div class="comparison">
      <section><div class="lane-title"><h3>Original student</h3>${verdictBadge(d.grade)}</div>
        ${d.original_turns.filter(t => t.turn >= s).map(t => turnCard(t, t.turn === s ? "replaced" : "", t.turn === s ? "Replaced by the teacher" : "")).join("")}
        ${gradeSummary(d.grade, d.baseline?.status)}</section>
      <section><div class="lane-title teacher"><h3>Teacher turn → student continues</h3>${c ? verdictBadge(c.grade) : ""}</div>
        <div class="continuations">${d.continuations.map((item, i) => `<button data-continuation="${i}" class="${i === state.continuation ? "active" : ""}">Continuation ${item.index + 1} · ${item.grade?.verdict?.correct === true ? "correct" : item.grade?.verdict?.correct === false ? "incorrect" : item.status}</button>`).join("")}</div>
        ${d.teacher ? turnCard(d.teacher, "teacher", "Teacher's turn") : notice("The teacher turn has not been generated yet.")}
        ${c ? `${c.turns.map(t => turnCard(t, "", "Student continues")).join("")}${gradeSummary(c.grade, c.status, `Continuation ${c.index + 1}`)}` : ""}</section></div>`;
}
function chartSVG(sel) {
  const turns = sel.turns[sel.estimator];
  const series = {d_think: turns.map(t => t.d_think), d_action: turns.map(t => t.d_action), d: sel.d, delta: sel.delta, sigma: sel.sigma};
  const count = sel.d.length, width = 850, height = 240, left = 52, right = 20, top = 16, bottom = 40;
  const values = Object.values(series).flat().filter(v => Number.isFinite(v));
  const low = Math.min(0, ...values), high = Math.max(1e-3, ...values), range = (high - low) * 1.1;
  const x = i => count === 1 ? width / 2 : left + i * (width - left - right) / (count - 1);
  const y = v => height - bottom - (v - low) / range * (height - top - bottom);
  let svg = `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Divergence and selection scores per turn">`;
  for (let i = 0; i <= 4; i++) { const v = low + range * i / 4; svg += `<line x1="${left}" x2="${width - right}" y1="${y(v)}" y2="${y(v)}" stroke="#e6eaed"/><text x="${left - 8}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`; }
  svg += `<line x1="${x(sel.selected_turn)}" x2="${x(sel.selected_turn)}" y1="${top}" y2="${height - bottom}" stroke="#7155a1" stroke-dasharray="4 4"/>`;
  for (const [key, data] of Object.entries(series)) {
    const points = data.map((v, i) => Number.isFinite(v) ? `${x(i)},${y(v)}` : null).filter(Boolean);
    svg += `<polyline points="${points.join(" ")}" fill="none" stroke="${colors[key]}" stroke-width="2"/>`;
    data.forEach((v, i) => { if (Number.isFinite(v)) svg += `<circle data-turn="${i}" cx="${x(i)}" cy="${y(v)}" r="${i === state.turn ? 6 : 4}" fill="${colors[key]}"><title>Turn ${i + 1} · ${curveLabels[key]} = ${num(v)}</title></circle>`; });
  }
  for (let i = 0; i < count; i++) svg += `<text data-turn="${i}" x="${x(i)}" y="${height - 14}" text-anchor="middle">Turn ${i + 1}</text>`;
  return `${svg}</svg><div class="chart-legend">${Object.keys(series).map(k => `<span><span class="dot" style="background:${colors[k]}"></span>${curveLabels[k]}</span>`).join("")}<span>Dashed: selected turn</span></div>`;
}
function runSummary() {
  // Where the selector intervened across this run, and how often that worked.
  const rows = {};
  for (const q of state.experiment.questions.filter(q => q.selected_turn != null)) {
    const key = q.selected_turn === q.turns - 1 ? "final turn" : `turn ${q.selected_turn + 1}`;
    rows[key] ||= {selected:0, completed:0, accepted:0};
    rows[key].selected++; rows[key].completed += ["accepted","rejected"].includes(q.outcome); rows[key].accepted += q.outcome === "accepted";
  }
  const entries = Object.entries(rows).sort(([a], [b]) => a === "final turn" ? 1 : b === "final turn" ? -1 : a.localeCompare(b, undefined, {numeric:true}));
  return entries.length ? disclosure("Run summary: where the teacher intervened", Object.fromEntries(entries.map(([k, r]) => [k, `${r.selected} selected · ${r.accepted}/${r.completed} accepted`]))) : "";
}
function renderSelection() {
  const sel = state.data.selection;
  if (!sel) return '<p class="empty">No steering selection is recorded for this attempt.</p>';
  const rows = sel.d.map((d, i) => { const t = sel.turns[sel.estimator][i]; return `<tr class="${i === sel.selected_turn ? "chosen" : ""} ${i === state.turn ? "inspected" : ""}" data-turn="${i}">
    <td>Turn ${i + 1}${i === sel.selected_turn ? " · selected" : ""}</td><td>${sel.candidates.includes(i) ? "yes" : "no"}</td><td>${t.think_contested}/${t.think_tokens}</td><td>${t.action_contested}/${t.action_tokens}</td>
    <td>${num(t.d_think)}</td><td>${num(t.d_action)}</td><td>${num(d)}</td><td>${num(sel.delta[i])}</td><td>${num(sel.w[i])}</td><td>${num(sel.sigma[i])}</td></tr>`; }).join("");
  return `<p class="small muted">Estimator <strong>${escapeHTML(sel.estimator)}</strong> · method <strong>${escapeHTML(sel.method)}</strong> · action weight η = ${sel.action_weight} · floor b = ${num(sel.floor)}. Segment means are over contested tokens (either model below 0.99 on the generated token); d = (1−η)·reasoning + η·action; δ = max(0, d − previous d); w = prefix trust; σ = w·δ.</p>
    ${runSummary()}${chartSVG(sel)}
    <div class="scroll-table"><table id="metrics-table"><thead><tr><th>Turn</th><th>Eligible</th><th>Reasoning tokens (contested/all)</th><th>Action tokens (contested/all)</th><th>d reasoning</th><th>d action</th><th>d</th><th>δ</th><th>w</th><th>σ</th></tr></thead><tbody>${rows}</tbody></table></div>
    <h3 style="margin-top:18px">Tokens of turn ${state.turn + 1}</h3><p class="small muted">${sel.estimator === "topk" ? "Red: the top-k reverse KL at the token's position (darker is larger; it is never negative)." : "Red: the teacher finds the student's token less likely than the student did; blue: more likely."} Uncolored: uncontested, not in the turn's mean. Gray: control tokens (think tags, end of turn), not scored.</p>
    <div id="token-info" class="token-info">Hover a token.</div><div id="tokens" class="token-text">Loading…</div>`;
}
async function loadTokens() {
  const turn = state.turn, data = await getJSON(`/api/tokens?${params({turn})}`).catch(error => ({error}));
  if (turn !== state.turn || !$("#tokens")) return;
  if (data.error) { $("#tokens").textContent = data.error.message; return; }
  const scale = Math.max(1e-6, ...data.tokens.filter(t => t.contested).map(t => Math.abs(t.score ?? 0)));
  $("#tokens").innerHTML = data.tokens.map((t, i) => {
    const s = t.score ?? 0, alpha = t.contested ? Math.min(1, Math.abs(s) / scale) * .85 : 0;
    const color = t.segment === "control" ? "#e3e7ea" : s >= 0 ? `rgba(196,81,92,${alpha})` : `rgba(70,124,176,${alpha})`;
    return `<span data-token="${i}" style="background:${color}">${escapeHTML(t.text)}</span>`;
  }).join("");
  $("#tokens").onmouseover = event => {
    const t = data.tokens[event.target.dataset?.token];
    if (t) $("#token-info").innerHTML = `<strong>${escapeHTML(JSON.stringify(t.text))}</strong> · id ${t.id} · ${t.segment}${t.contested ? " · contested" : ""} · student log p ${num(t.student_logprob)} · teacher log p ${num(t.teacher_logprob)} · ${escapeHTML(data.estimator)} score ${num(t.score)}`;
  };
}
function renderSettings() {
  const e = state.experiment, d = state.data;
  const downloads = ["episode","grade","candidate"].map(kind => `<a href="/api/artifact?${params({kind})}">${kind}.json</a>`).join(" · ");
  const sessions = Object.entries(e.provenance).flatMap(([stage, list]) => list.map(s => `${stage}: ${s.started_at_utc} · ${s.git?.commit?.slice(0, 10) || "no git"}${s.git?.dirty ? " · uncommitted changes saved" : ""}`));
  return `<div class="downloads"><strong>Raw artifacts</strong> ${downloads}</div>
    ${disclosure("Run folders", e.paths)}${disclosure("Provenance sessions", sessions)}
    ${Object.entries(e.configs).map(([stage, config]) => disclosure(`${stage} config`, config)).join("")}
    ${Object.entries(e.summaries).map(([stage, summary]) => disclosure(`${stage} summary`, summary)).join("")}
    ${d.teacher_prompt ? rawDisclosure("Teacher request (its system prompt and the student's history)", d.teacher_prompt) : ""}
    <div class="transcript-guide"><div class="syntax-legend"><span class="syntax-boundary">ChatML boundaries</span><span class="syntax-thinking">&lt;think&gt;</span><span class="syntax-call">&lt;tool_call&gt;</span><span class="syntax-response">&lt;tool_response&gt;</span></div>
    <p>One assistant turn is one model response; &lt;|im_end|&gt; closes it and the tool results follow.</p></div>`;
}

document.addEventListener("click", event => {
  const target = event.target.closest("[data-question],[data-tab],[data-turn],[data-continuation]");
  if (!target) return;
  if (target.dataset.question) loadQuestion(state.experiment.questions.find(q => q.id === target.dataset.question && q.attempt === Number(target.dataset.attempt)));
  else if (target.dataset.tab) { state.tab = target.dataset.tab; renderDetail(); saveLocation(); }
  else if (target.dataset.continuation) { state.continuation = Number(target.dataset.continuation); renderDetail(); }
  else if (target.dataset.turn) { state.turn = Number(target.dataset.turn); renderDetail(); document.querySelector(`[data-turn-card="${state.turn}"]`)?.scrollIntoView({block:"start"}); }
});
$("#run-select").addEventListener("change", event => loadExperiment(event.target.value));
$("#refresh").addEventListener("click", refreshRuns);
for (const id of ["#search", "#outcome-filter", "#category-filter"]) $(id).addEventListener("input", renderQuestions);
refreshRuns();
