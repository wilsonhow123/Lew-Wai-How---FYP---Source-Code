/* =====================================================
   TurnoverInsight - UAT front end
   Plain JavaScript. No framework.
   ===================================================== */

/* -----------------------------------------------------
   1. SERVER ADDRESS
   The Flask server also serves this website, so the address below works as it is.
   If index.html is opened as a file, the page calls the server on this computer (port 5000).

   The page sends:  { "employees": [ { "id", "title", "place", "likes", "dislikes" } ] }
   The server answers: { "results": [ {
        "id": "...",
        "category": "Low" | "Medium" | "High",
        "score": 0.41,                   // probability of the predicted category (0 to 1)
        "priority": "Low" | "Moderate" | "High",   // retention priority (SRPI)
        "job_level_name": "Senior level",
        "shap": [ { "word": "Dislikes tone", "value": 0.21, "input": -0.6 }, ... ],   // positive = raises the High risk
        "topics": ["Dislikes: Culture and management", ...],
        "summary": ["sentence", "sentence", ...]
   } ] }
   ----------------------------------------------------- */
const API_BASE = (location.protocol === "file:") ? "http://localhost:5000" : "";
const API_URL = API_BASE + "/api/predict";
const EXPLAIN_URL = API_BASE + "/api/explain";     // Gemini writes the summary (the key stays on the server)
const GLOSSARY_URL = API_BASE + "/api/glossary";   // description of every field in the SHAP chart

/* -----------------------------------------------------
   2. CALL THE MODEL
   ----------------------------------------------------- */
let groupTopics = null;   // common topics of the uploaded group (KMeans, from the backend)

async function evaluate(employees) {
  let res;
  try {
    res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ employees: employees })
    });
  } catch (err) {
    throw new Error("The server could not be reached. Please check that the backend is running.");
  }

  let data = null;
  try { data = await res.json(); } catch (err) { /* the answer has no JSON body */ }

  if (!res.ok) throw new Error((data && data.error) || "The server returned an error (" + res.status + ").");
  if (!data || !Array.isArray(data.results) || data.results.length !== employees.length) {
    throw new Error("The server returned an answer that the page cannot read.");
  }
  groupTopics = data.group_topics && typeof data.group_topics === "object" ? data.group_topics : null;
  return data.results;
}

/* -----------------------------------------------------
   3. HELPERS
   ----------------------------------------------------- */
function $(id) { return document.getElementById(id); }

function esc(text) {
  const d = document.createElement("div");
  d.textContent = String(text == null ? "" : text);
  return d.innerHTML;
}

function pct(x) { return Math.round(x * 100) + "%"; }

function badge(category) {
  return '<span class="badge badge-' + category.toLowerCase() + '">' + esc(category) + ' risk</span>';
}

function prioBadge(priority) {
  return '<span class="badge prio prio-' + priority.toLowerCase() + '">' + esc(priority) + ' priority</span>';
}

function meterColor(category) {
  return { Low: "var(--low)", Medium: "var(--mid)", High: "var(--high)" }[category];
}

/* The 8 fields with the largest effect (the chart and the description use the same list) */
function topShap(shap) {
  return (shap || []).slice().sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 8);
}

/* SHAP bar chart: green bars on the left lower the risk, red bars on the right raise it */
function shapChart(shap) {
  if (!shap || shap.length === 0) {
    return '<p class="muted">No clear points were found for this result.</p>';
  }
  const top = topShap(shap);
  const max = Math.max.apply(null, top.map(s => Math.abs(s.value))) || 1;
  let html = '<div class="shap-legend"><span>&larr; Lowers risk</span><span>Raises risk &rarr;</span></div>';
  top.forEach(s => {
    const width = (Math.abs(s.value) / max) * 50; // each side is 50% of the track
    const cls = s.value >= 0 ? "pos" : "neg";
    const sign = s.value >= 0 ? "+" : "";
    html += '<div class="shap-row">' +
      '<span class="shap-word" title="' + esc(s.word + (typeof s.input === "number" ? " = " + s.input : "")) + '">' + esc(s.word) + '</span>' +
      '<div class="shap-track"><div class="shap-fill ' + cls + '" style="width:' + width + '%"></div></div>' +
      '<span class="shap-val">' + sign + s.value.toFixed(2) + '</span></div>';
  });
  return html;
}

/* ---------- Description of the fields under the SHAP chart ---------- */
let glossary = {};
let glossaryReady = Promise.resolve();

function loadGlossary() {
  glossaryReady = fetch(GLOSSARY_URL)
    .then(res => (res.ok ? res.json() : {}))
    .then(data => { glossary = data || {}; })
    .catch(() => { glossary = {}; });
}

function fieldHelp(shap, open) {
  const items = topShap(shap).filter(s => glossary[s.feature]).map(s =>
    '<li><b>' + esc(glossary[s.feature].label) + '</b>' + esc(glossary[s.feature].how) + '</li>');
  if (items.length === 0) return "";
  return '<details class="field-help"' + (open ? " open" : "") + '>' +
    '<summary>What do these points mean?</summary>' +
    '<p class="field-help-note">Each bar shows how much one point pushed the risk up (red) or down (green). ' +
    'A longer bar means a bigger push. The points come from the comments and the details entered for this employee.</p>' +
    '<ul>' + items.join("") + '</ul></details>';
}

/* ---------- Summary: Gemini writes it, the standard summary is the fallback ---------- */
const AI_CONCURRENCY = 3;   // how many Gemini requests run at the same time
const aiState = new WeakMap();   // result -> { state: "pending" | "done" | "failed" | "off", lines }
let aiQueue = [];
let aiRunning = 0;
let aiOff = false;          // true when the server has no Gemini key
let ridCounter = 0;

function rid(r) {
  if (!r._rid) r._rid = ++ridCounter;
  return r._rid;
}

function paragraphs(lines) {
  return lines.map(l => '<p class="summary-text">' + esc(l) + '</p>').join("");
}

/* The AI note has labelled sections. Each one is shown in its own coloured box */
const SUMMARY_SECTIONS = [
  { re: /^result$/i, title: "Result", cls: "sec-result", icon: "1" },
  { re: /^why this result$/i, title: "Why this result", cls: "sec-why", icon: "2" },
  { re: /^what may be behind it$/i, title: "What may be behind it", cls: "sec-behind", icon: "3" },
  { re: /^what hr can do$/i, title: "What HR can do", cls: "sec-do", icon: "4" },
  { re: /^questions to ask$/i, title: "Questions to ask in the conversation", cls: "sec-ask", icon: "5" }
];

/* Returns a list of sections, or null when the text has no labels (then it is shown as plain paragraphs) */
function parseSummary(lines) {
  const sections = [];
  let cur = null;
  lines.forEach(raw => {
    const line = String(raw).replace(/\*+/g, "").replace(/^[#\-\s]+/, "").trim();
    if (!line) return;
    const m = line.match(/^([A-Za-z ]{3,30}?)\s*:\s*(.*)$/);
    const def = m && SUMMARY_SECTIONS.find(d => d.re.test(m[1].trim()));
    if (def) {
      cur = { def: def, text: [], items: [] };
      sections.push(cur);
      if (m[2]) cur.text.push(m[2]);
      return;
    }
    if (!cur) return;
    // Accepts "Action (this week):" and also "Action (when) this week:"
    const item = line.match(/^(action|question)\s*(?:\(([^)]*)\))?\s*(?:\(?\s*(this week|this month|next quarter)\s*\)?)?\s*:\s*(.*)$/i);
    if (item) {
      const when = /^when$/i.test(item[2] || "") ? "" : (item[2] || "");
      cur.items.push({ when: when || item[3] || "", body: item[4] });
    }
    else cur.text.push(line);
  });
  return sections.length >= 2 ? sections : null;
}

/* Bold the percentages and colour the words that show the direction of a point */
function emphasise(text) {
  return esc(text)
    .replace(/(\d+%)/g, "<b>$1</b>")
    .replace(/\b(raised|raise|increased|pushed up)\b/gi, '<span class="w-up">$1</span>')
    .replace(/\b(lowered|lower|reduced|pushed down)\b/gi, '<span class="w-down">$1</span>');
}

function sectionsHtml(sections) {
  return '<div class="sum-grid">' + sections.map((sec, n) => {
    const d = sec.def;
    const body = sec.text.map(t => '<p>' + emphasise(t) + '</p>').join("");
    const items = sec.items.length
      ? '<ol class="sum-items">' + sec.items.map(it =>
          '<li>' + (it.when ? '<span class="when">' + esc(it.when) + '</span>' : '') + '<span>' + emphasise(it.body) + '</span></li>').join("") + '</ol>'
      : "";
    return '<section class="sum-sec ' + d.cls + '"><h5><span class="sum-icon">' + (n + 1) + '</span>' + d.title + '</h5>' + body + items + '</section>';
  }).join("") + '</div>';
}

function summaryInner(r) {
  const ai = aiState.get(r) || { state: "none" };
  if (ai.state === "pending") return '<p class="ai-status">Writing the explanation...</p>';
  if (ai.state === "done") {
    const sections = parseSummary(ai.lines);
    return '<span class="src-tag ai">Written by AI (Gemini)</span>' + (sections ? sectionsHtml(sections) : paragraphs(ai.lines)) +
      '<p class="ai-note">The AI wrote this summary from the results above. It does not see the original comments. The reasons are possible reasons. HR should confirm them in a conversation.</p>';
  }
  // Standard summary (template). Say why it is shown when the AI summary was expected
  const why = ai.state === "failed" ? " The AI summary could not be loaded, so this one is shown."
    : ai.state === "off" ? " The AI summary is not turned on." : "";
  const std = Array.isArray(r.summary) ? r.summary : [];
  const stdSections = parseSummary(std);
  return '<span class="src-tag std">Standard summary</span>' + (stdSections ? sectionsHtml(stdSections) : paragraphs(std)) +
    '<p class="ai-note">Written from a fixed template using the results above. It has no possible reasons and no questions to ask, because only the AI summary writes those.' + why + '</p>';
}

function refreshSummary(r) {
  document.querySelectorAll('[data-summary-rid="' + rid(r) + '"]').forEach(el => { el.innerHTML = summaryInner(r); });
}

function setAi(r, state, lines) {
  aiState.set(r, { state: state, lines: lines });
  refreshSummary(r);
}

function requestAi(emp, r) {
  if (aiOff) return;
  const current = aiState.get(r);
  if (current) return;   // each result asks Gemini only once
  aiState.set(r, { state: "pending" });
  aiQueue.push({ emp: emp, r: r });
  pumpAiQueue();
}

function pumpAiQueue() {
  while (aiRunning < AI_CONCURRENCY && aiQueue.length > 0) {
    const job = aiQueue.shift();
    aiRunning++;
    fetchAi(job).then(() => { aiRunning--; pumpAiQueue(); });
  }
}

async function fetchAi(job) {
  const r = job.r;
  try {
    const res = await fetch(EXPLAIN_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: job.emp.title,
        result: {
          category: r.category,
          priority: r.priority,
          job_level_name: r.job_level_name,
          probabilities: r.probabilities,
          shap: (r.shap || []).map(s => ({ feature: s.feature, input: s.input, value: s.value })),
          topics: r.topics,
          swapped: r.swapped
        }
      })
    });
    let data = null;
    try { data = await res.json(); } catch (err) { /* no JSON body */ }

    if (res.status === 503) {          // the server has no Gemini key: keep the standard summary
      aiOff = true;
      setAi(r, "off");
      aiQueue.splice(0).forEach(j => setAi(j.r, "off"));
      return;
    }
    if (!res.ok || !data || !Array.isArray(data.summary) || data.summary.length === 0) {
      throw new Error((data && data.error) || "status " + res.status);
    }
    setAi(r, "done", data.summary);
  } catch (err) {
    console.warn("Gemini explanation failed:", err.message);
    setAi(r, "failed");
  }
}

/* The details that were entered for this employee, so the reader can compare them with the result */
function inputBox(emp) {
  const text = v => v ? '<p class="input-text">' + esc(v) + '</p>' : '<p class="muted">Not provided</p>';
  return '<div class="sub-box input-box"><h4>Input of this employee</h4>' +
    '<div class="input-meta"><span><b>Job title:</b> ' + esc(emp.title || "Not provided") + '</span>' +
    '<span><b>Place:</b> ' + esc(emp.place || "Not provided") + '</span></div>' +
    '<div class="input-cols"><div><h5>Likes</h5>' + text(emp.likes) + '</div>' +
    '<div><h5>Dislikes</h5>' + text(emp.dislikes) + '</div></div></div>';
}

/* Notice shown when the Likes and Dislikes text looked reversed and the system switched them */
function swapBox(r) {
  if (!r.swapped) return "";
  return '<div class="swap-box"><b>Likes and Dislikes were switched</b>' +
    'The Likes comment sounded negative and the Dislikes comment sounded positive, so they may have been entered in the wrong boxes. ' +
    'The system switched them before scoring. Please check the input above. If it was correct, treat this result with care.</div>';
}

const COLORS = { Low: "#2E9E6B", Moderate: "#D58A12", Medium: "#D58A12", High: "#D14B4B" };

/* Donut chart (SVG, no library). parts: [{ label, value, color }] */
function donut(parts) {
  const total = parts.reduce((a, p) => a + p.value, 0);
  if (!total) return "";
  let offset = 25;   // start at the top
  let rings = "";
  parts.forEach(p => {
    if (!p.value) return;
    const len = (p.value / total) * 100;
    rings += '<circle cx="21" cy="21" r="15.9155" fill="none" stroke="' + p.color + '" stroke-width="6" ' +
      'stroke-dasharray="' + len + ' ' + (100 - len) + '" stroke-dashoffset="' + offset + '"><title>' +
      esc(p.label + ": " + p.value + " (" + Math.round(len) + "%)") + '</title></circle>';
    offset -= len;
  });
  const label = parts.map(p => p.label + " " + p.value).join(", ");
  return '<svg viewBox="0 0 42 42" role="img" aria-label="' + esc(label) + '">' +
    '<circle cx="21" cy="21" r="15.9155" fill="none" stroke="#EEF1F5" stroke-width="6"></circle>' + rings +
    '<text x="21" y="20.5" text-anchor="middle" font-size="7" font-weight="700" fill="#1F2937">' + total + '</text>' +
    '<text x="21" y="26" text-anchor="middle" font-size="3.2" fill="#6B7280">employees</text></svg>';
}

/* Chance of each group. The group of the result is marked, and a close call is pointed out */
function groupChances(r) {
  const probs = r.probabilities || {};
  const names = ["Low", "Medium", "High"];
  const others = names.filter(n => n !== r.category).sort((a, b) => (probs[b] || 0) - (probs[a] || 0));
  const next = others[0];
  const gap = (probs[r.category] || 0) - (probs[next] || 0);
  const rows = names.map(n => {
    const v = probs[n] || 0;
    const mine = n === r.category;
    return '<div class="prob-row' + (mine ? ' mine' : '') + '"><span>' + n + '</span>' +
      '<div class="bar-track"><i style="width:' + pct(v) + ';background:' + meterColor(n) + '"></i></div>' +
      '<span class="prob-val">' + pct(v) + (mine ? ' &larr; result' : '') + '</span></div>';
  }).join("");
  const close = Math.abs(gap) <= 0.10
    ? '<p class="close-note">This is a close result. ' + next + ' is only ' + Math.round(Math.abs(gap) * 100) +
      ' points ' + (gap >= 0 ? "behind" : "ahead") + '.</p>'
    : "";
  return '<p class="score-text">Chance of each group</p>' + rows + close;
}

/* Extra words for a tone that raises the risk, so a positive Likes comment is not read as a bad thing */
function toneNotes(shap) {
  const notes = [];
  (shap || []).forEach(s => {
    if (!(s.value > 0) || typeof s.input !== "number") return;
    if (s.feature === "Likes_sentiment") {
      notes.push("<b>Tone of Likes:</b> " + (s.input >= 0.15
        ? "the Likes comment is positive, but it is less positive than the Likes of employees with low risk. This is why it raises the risk."
        : "the Likes comment is less positive than the Likes of employees with low risk. This is why it raises the risk."));
    } else if (s.feature === "Dislikes_sentiment") {
      notes.push("<b>Tone of Dislikes:</b> " + (s.input <= -0.15
        ? "the Dislikes comment is more negative than the Dislikes of employees with low risk."
        : "the tone of the Dislikes comment is closer to the Dislikes of employees with higher risk."));
    }
  });
  return notes.length ? '<div class="tone-notes">' + notes.map(n => "<p>" + n + "</p>").join("") + "</div>" : "";
}

/* One full result block (input + category + chart + field description + summary) */
function resultBlock(emp, r, openHelp) {
  return inputBox(emp) + swapBox(r) +
    '<div class="result-grid" style="margin-top:18px">' +
      '<div class="sub-box">' +
        '<h4>Turnover intention category</h4>' +
        '<div class="category-big">' + badge(r.category) + '</div>' + groupChances(r) +
        '<div class="priority-box"><h4>Retention priority</h4>' + prioBadge(r.priority || "Low") +
        '<p class="muted">Based on the chance of High turnover intention (' + pct((r.probabilities || {}).High || 0) + ') and the job level (' +
        esc((r.job_level_name || "").toLowerCase()) + '). A higher priority means this employee should be discussed first.</p></div>' +
      '</div>' +
      '<div class="sub-box"><h4>Why this result</h4>' + shapChart(r.shap) + toneNotes(r.shap) + fieldHelp(r.shap, openHelp) + '</div>' +
    '</div>' +
    '<div class="sub-box" style="margin-top:18px"><h4>Summary</h4>' +
      '<div data-summary-rid="' + rid(r) + '">' + summaryInner(r) + '</div></div>';
}

function showError(msg) {
  const el = $("errorMsg");
  el.textContent = msg;
  el.classList.remove("hidden");
  el.scrollIntoView({ behavior: "smooth", block: "center" });
}
function clearError() { $("errorMsg").classList.add("hidden"); }

/* Show the loading box and move the page down to it, so the user can see that the work is running */
function setLoading(on, count) {
  $("loading").classList.toggle("hidden", !on);
  ["btnEvalSingle", "btnEvalMulti"].forEach(id => {
    const b = $(id);
    if (!b) return;
    if (on) { b.disabled = true; b.dataset.label = b.textContent; b.textContent = "Evaluating..."; }
    else { b.textContent = b.dataset.label || "Evaluate"; b.disabled = (id === "btnEvalMulti" && batchEmployees.length === 0); }
  });
  if (on) {
    $("results").classList.add("hidden");
    $("loadingText").textContent = count > 1 ? "Evaluating " + count + " employees, please wait..." : "Evaluating, please wait...";
    $("loadingSub").textContent = count > 20 ? "This can take about a minute for a large file. Please keep this page open." : "";
    $("loading").scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

/* -----------------------------------------------------
   4. PAGE SETUP (runs only on the prediction page)
   ----------------------------------------------------- */
let batchEmployees = [];
let batchResults = [];

function initPredictPage() {
  if (!$("tabSingle")) return; // not the prediction page

  loadGlossary();

  // Tabs
  $("tabSingle").addEventListener("click", () => switchMode("single"));
  $("tabMultiple").addEventListener("click", () => switchMode("multiple"));

  // Single input
  $("btnFillExample").addEventListener("click", fillExample);
  $("singleForm").addEventListener("submit", e => { e.preventDefault(); runSingle(); });

  // Multiple input
  $("fileInput").addEventListener("change", e => handleFile(e.target.files[0]));
  $("btnEvalMulti").addEventListener("click", runMultiple);
  $("btnMore").addEventListener("click", openModal);
  $("btnReport").addEventListener("click", downloadReport);
  $("modalClose").addEventListener("click", closeModal);
  $("modal").addEventListener("click", e => { if (e.target === $("modal")) closeModal(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("modal").classList.contains("hidden")) closeModal(); });
  $("detailBack").addEventListener("click", showList);
  $("fSearch").addEventListener("input", renderEmployeeList);
  ["fCategory", "fPriority"].forEach(id => $(id).addEventListener("change", renderEmployeeList));

  // Drag and drop
  const dz = $("dropzone");
  ["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", e => handleFile(e.dataTransfer.files[0]));
}

function switchMode(mode) {
  const single = mode === "single";
  $("tabSingle").classList.toggle("active", single);
  $("tabMultiple").classList.toggle("active", !single);
  $("singleForm").classList.toggle("hidden", !single);
  $("multiForm").classList.toggle("hidden", single);
  $("results").classList.add("hidden");
  clearError();
}

function fillExample() {
  $("inTitle").value = "Software Engineer";
  $("inPlace").value = "Kuala Lumpur";
  $("inLikes").value = "Supportive team and flexible working hours. Good learning opportunities and a helpful mentor.";
  $("inDislikes").value = "Too much overtime and heavy workload. Salary is low and promotions are slow.";
}

/* ---------- Single ---------- */
async function runSingle() {
  clearError();
  const emp = {
    id: "Employee",
    title: $("inTitle").value.trim(),
    place: $("inPlace").value.trim(),
    likes: $("inLikes").value.trim(),
    dislikes: $("inDislikes").value.trim()
  };
  if (!emp.likes && !emp.dislikes) {
    showError("Please enter at least the Likes or the Dislikes.");
    return;
  }

  setLoading(true, 1);
  aiQueue.length = 0;
  try {
    const results = await evaluate([emp]);
    await glossaryReady;
    const r = results[0];
    requestAi(emp, r);
    $("results").classList.remove("hidden");
    $("multiResult").classList.add("hidden");
    const box = $("singleResult");
    box.classList.remove("hidden");
    box.innerHTML = '<div class="panel fade-in"><h2 class="panel-title">Result</h2>' +
      resultBlock(emp, r, false) + '</div>';
    box.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    showError("Could not evaluate: " + err.message);
  }
  setLoading(false);
}

/* ---------- Multiple ---------- */
function handleFile(file) {
  clearError();
  $("btnEvalMulti").disabled = true;
  $("fileInfo").classList.add("hidden");
  if (!file) return;

  if (typeof XLSX === "undefined") {
    showError("The file reader could not be loaded. Please check your internet connection and refresh the page.");
    return;
  }

  const reader = new FileReader();
  reader.onload = e => {
    try {
      const wb = XLSX.read(e.target.result, { type: "array" });
      const sheet = wb.Sheets[wb.SheetNames[0]];
      const rows = XLSX.utils.sheet_to_json(sheet, { defval: "" });
      batchEmployees = rowsToEmployees(rows);

      if (batchEmployees.length === 0) {
        showError("No valid rows found. Please check that the file has the columns Likes, Dislikes, Title and Place.");
        return;
      }
      $("fileInfo").textContent = file.name + " - " + batchEmployees.length + " employees found.";
      $("fileInfo").classList.remove("hidden");
      $("btnEvalMulti").disabled = false;
    } catch (err) {
      showError("This file could not be read. Please use a valid Excel or CSV file.");
    }
  };
  reader.readAsArrayBuffer(file);
}

/* Match column names without caring about upper or lower case */
function rowsToEmployees(rows) {
  const list = [];
  rows.forEach((row, i) => {
    const get = name => {
      const key = Object.keys(row).find(k => k.trim().toLowerCase() === name);
      return key ? String(row[key]).trim() : "";
    };
    const emp = {
      id: get("name") || get("id") || "Employee " + (i + 1),
      title: get("title"),
      place: get("place"),
      likes: get("likes"),
      dislikes: get("dislikes")
    };
    if (emp.likes || emp.dislikes) list.push(emp);
  });
  return list;
}

async function runMultiple() {
  clearError();
  setLoading(true, batchEmployees.length);
  aiQueue.length = 0;
  try {
    batchResults = await evaluate(batchEmployees);
    await glossaryReady;
    $("results").classList.remove("hidden");
    $("singleResult").classList.add("hidden");
    $("multiResult").classList.remove("hidden");

    renderOverview();
    fillFilter();
    $("multiResult").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    showError("Could not evaluate: " + err.message);
  }
  setLoading(false);
}

function barRow(label, count, total, color) {
  const w = total ? (count / total) * 100 : 0;
  return '<div class="bar-row"><span>' + esc(label) + '</span>' +
    '<div class="bar-track"><i style="width:' + w + '%;' + (color ? 'background:' + color : '') + '"></i></div>' +
    '<span class="bar-count">' + count + ' (' + Math.round(w) + '%)</span></div>';
}

/* Group overview: category counts + common topics */
function renderOverview() {
  const total = batchResults.length;
  const counts = { Low: 0, Medium: 0, High: 0 };
  const prio = { High: 0, Moderate: 0, Low: 0 };

  batchResults.forEach(r => {
    counts[r.category]++;
    prio[r.priority] = (prio[r.priority] || 0) + 1;
  });

  $("distPie").innerHTML = donut([
    { label: "Low", value: counts.Low, color: COLORS.Low },
    { label: "Medium", value: counts.Medium, color: COLORS.Medium },
    { label: "High", value: counts.High, color: COLORS.High }
  ]);
  $("prioPie").innerHTML = donut([
    { label: "Low priority", value: prio.Low, color: COLORS.Low },
    { label: "Moderate priority", value: prio.Moderate, color: COLORS.Moderate },
    { label: "High priority", value: prio.High, color: COLORS.High }
  ]);

  const swapped = batchResults.filter(r => r.swapped).length;
  const note = $("swapNote");
  note.classList.toggle("hidden", swapped === 0);
  if (swapped) {
    note.textContent = swapped + (swapped === 1 ? " employee has" : " employees have") +
      " Likes and Dislikes that looked reversed. The system switched them before scoring. They are marked in the employee list.";
  }

  $("distBars").innerHTML =
    barRow("Low", counts.Low, total, "var(--low)") +
    barRow("Medium", counts.Medium, total, "var(--mid)") +
    barRow("High", counts.High, total, "var(--high)");

  $("prioBars").innerHTML =
    barRow("High priority", prio.High, total, "var(--high)") +
    barRow("Moderate priority", prio.Moderate, total, "var(--mid)") +
    barRow("Low priority", prio.Low, total, "var(--low)");

  const g = groupTopics || {};
  $("topicBars").innerHTML = topicLegend() + topicSection("Dislikes", g.Dislikes) + topicSection("Likes", g.Likes) +
    '<p class="muted topic-note">These topics come only from the comments in this upload. A different file can give different topics.</p>';
}

/* ---------- Common topics: size of each topic and the risk groups of its employees ---------- */
const TOPIC_MIN_FOR_SHARE = 3;   // a topic needs at least this many employees before its High share is compared

/* Adds the number of Low / Medium / High employees to each topic */
function topicStats(groups) {
  return (groups || []).map(t => {
    const mix = { Low: 0, Medium: 0, High: 0 };
    const known = Array.isArray(t.members);
    if (known) t.members.forEach(i => { const r = batchResults[i]; if (r && mix[r.category] !== undefined) mix[r.category]++; });
    return Object.assign({}, t, { mix: mix, hasMix: known });
  });
}

/* Plain sentences about the topics. Used on the page and in the PDF */
function topicInsight(title, stats) {
  if (!stats.length) return [];
  const top = stats[0];
  const out = ["The most common " + title.toLowerCase() + " topic is “" + top.name + "”. It was written by " + top.count + " of " + top.total +
    " employees (" + Math.round(top.count / top.total * 100) + "%)."];
  if (stats.every(t => t.hasMix)) {
    const ranked = stats.filter(t => t.count >= TOPIC_MIN_FOR_SHARE)
      .map(t => Object.assign({ share: t.mix.High / t.count }, t)).sort((x, y) => y.share - x.share);
    if (ranked.length && ranked[0].mix.High > 0) {
      const h = ranked[0];
      out.push("Employees who wrote about “" + h.name + "” have the highest share of High turnover intention: " +
        h.mix.High + " of " + h.count + " (" + Math.round(h.share * 100) + "%).");
    } else if (ranked.length) {
      out.push("No employee in these topics is in the High turnover intention group.");
    }
  }
  return out;
}

function topicLegend() {
  const item = (c, t) => '<span><i style="background:' + c + '"></i>' + t + '</span>';
  return '<div class="topic-legend">' + item(COLORS.Low, "Low") + item(COLORS.Medium, "Medium") + item(COLORS.High, "High") +
    '<em>Colour = turnover intention group of the employees in the topic</em></div>';
}

function topicSection(title, groups) {
  if (!groups || !groups.length) {
    return '<h4 class="topic-title">' + title + ' comments</h4>' +
      '<p class="muted">No topics can be shown. At least 10 employees with a ' + title + ' comment are needed.</p>';
  }
  const stats = topicStats(groups);
  const max = Math.max.apply(null, stats.map(t => t.count));
  const rows = stats.map(t => {
    const seg = (cat, color) => t.mix[cat]
      ? '<i style="width:' + (t.mix[cat] / t.count * 100) + '%;background:' + color + '" title="' + cat + ': ' + t.mix[cat] + '"></i>' : "";
    const bar = t.hasMix ? seg("Low", COLORS.Low) + seg("Medium", COLORS.Medium) + seg("High", COLORS.High)
      : '<i style="width:100%;background:var(--blue)"></i>';
    const detail = t.hasMix ? '<span class="topic-mix">Low ' + t.mix.Low + ' &middot; Medium ' + t.mix.Medium + ' &middot; High ' + t.mix.High + '</span>' : "";
    return '<div class="topic-row">' +
      '<span class="topic-name">' + esc(t.name) + '</span>' +
      '<div class="topic-track"><div class="topic-stack" style="width:' + (t.count / max * 100) + '%">' + bar + '</div></div>' +
      '<span class="bar-count">' + t.count + ' (' + Math.round(t.count / t.total * 100) + '%)</span>' +
      '<p class="topic-example">' + detail + 'Example: &ldquo;' + esc(t.example) + '&rdquo;</p></div>';
  }).join("");
  const insight = topicInsight(title, stats).map(x => '<p>' + esc(x) + '</p>').join("");
  return '<h4 class="topic-title">' + title + ' comments</h4>' + rows + '<div class="topic-insight">' + insight + '</div>';
}

function fillFilter() {
  $("fSearch").value = "";
  $("fCategory").value = "all";
  $("fPriority").value = "all";
}

/* ---------- Downloadable report: a PDF made in the browser (jsPDF) ---------- */
function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/* The PDF font only has basic Latin letters, so other characters are replaced */
function pdfText(v) {
  return String(v == null ? "" : v).replace(/[\u201c\u201d]/g, '"').replace(/[\u2018\u2019]/g, "'").replace(/[^\x20-\x7E -ÿ]/g, "?");
}

/* Donut chart drawn with filled sectors. parts: [{ label, value, color }] */
function pdfDonut(doc, cx, cy, r, parts) {
  const total = parts.reduce((a, p) => a + p.value, 0);
  if (!total) return;
  let angle = -Math.PI / 2;   // start at the top
  parts.forEach(p => {
    if (!p.value) return;
    const sweep = (p.value / total) * Math.PI * 2;
    const steps = Math.max(2, Math.ceil(sweep / 0.05));
    const pts = [[cx, cy]];
    for (let i = 0; i <= steps; i++) {
      const t = angle + (sweep * i) / steps;
      pts.push([cx + r * Math.cos(t), cy + r * Math.sin(t)]);
    }
    const lines = [];
    for (let i = 1; i < pts.length; i++) lines.push([pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]]);
    const c = hexToRgb(p.color);
    doc.setFillColor(c[0], c[1], c[2]);
    doc.lines(lines, pts[0][0], pts[0][1], [1, 1], "F", true);
    angle += sweep;
  });
  doc.setFillColor(255, 255, 255);
  doc.circle(cx, cy, r * 0.58, "F");
  doc.setTextColor(31, 41, 55);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.text(String(total), cx, cy + 1, { align: "center" });
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8);
  doc.setTextColor(107, 114, 128);
  doc.text("employees", cx, cy + 6, { align: "center" });
}

function buildReportPdf() {
  const { jsPDF } = window.jspdf;
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const W = 210, M = 14;
  const total = batchResults.length;
  const counts = { Low: 0, Medium: 0, High: 0 };
  const prio = { Low: 0, Moderate: 0, High: 0 };
  batchResults.forEach(r => { counts[r.category]++; prio[r.priority] = (prio[r.priority] || 0) + 1; });
  const swapped = batchResults.filter(r => r.swapped).length;
  const navy = [30, 58, 95];
  const date = new Date().toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });

  const heading = (text, y) => {
    doc.setFont("helvetica", "bold"); doc.setFontSize(13); doc.setTextColor(navy[0], navy[1], navy[2]);
    doc.text(text, M, y);
  };
  const note = (text, y) => {
    doc.setFont("helvetica", "normal"); doc.setFontSize(9.5);
    const lines = doc.splitTextToSize(pdfText(text), W - 2 * M - 10);
    doc.setFillColor(253, 241, 220); doc.rect(M, y, W - 2 * M, lines.length * 4.6 + 4, "F");
    doc.setFillColor(213, 138, 18); doc.rect(M, y, 1.2, lines.length * 4.6 + 4, "F");
    doc.setFont("helvetica", "normal"); doc.setFontSize(9.5); doc.setTextColor(55, 65, 81);
    doc.text(lines, M + 5, y + 5.5);
    return y + lines.length * 4.6 + 8;
  };

  // Title and key numbers
  doc.setFont("helvetica", "bold"); doc.setFontSize(20); doc.setTextColor(navy[0], navy[1], navy[2]);
  doc.text("Turnover Risk Report", M, 20);
  doc.setFont("helvetica", "normal"); doc.setFontSize(9.5); doc.setTextColor(107, 114, 128);
  doc.text("Created on " + date + "  |  TurnoverInsight (UAT version)", M, 26);

  const kpis = [["Employees", total], ["High turnover intention", counts.High], ["High retention priority", prio.High]];
  const kw = (W - 2 * M - 8) / 3;
  kpis.forEach((k, i) => {
    const x = M + i * (kw + 4);
    doc.setFillColor(232, 241, 251); doc.roundedRect(x, 32, kw, 20, 2, 2, "F");
    doc.setFont("helvetica", "bold"); doc.setFontSize(18); doc.setTextColor(navy[0], navy[1], navy[2]);
    doc.text(String(k[1]), x + 5, 42);
    doc.setFont("helvetica", "normal"); doc.setFontSize(9); doc.setTextColor(55, 65, 81);
    doc.text(k[0], x + 5, 48);
  });
  let y = 58;
  if (swapped) {
    y = note(swapped + (swapped === 1 ? " employee has" : " employees have") +
      " Likes and Dislikes that looked reversed. They were switched before scoring and are marked in the table.", y);
  }

  // Charts
  heading("Group overview", y + 6);
  const catParts = [
    { label: "Low", value: counts.Low, color: COLORS.Low },
    { label: "Medium", value: counts.Medium, color: COLORS.Medium },
    { label: "High", value: counts.High, color: COLORS.High }
  ];
  const prioParts = [
    { label: "Low priority", value: prio.Low, color: COLORS.Low },
    { label: "Moderate priority", value: prio.Moderate, color: COLORS.Moderate },
    { label: "High priority", value: prio.High, color: COLORS.High }
  ];
  const drawChart = (title, parts, x0) => {
    doc.setFont("helvetica", "bold"); doc.setFontSize(10); doc.setTextColor(31, 41, 55);
    doc.text(title, x0, y + 16);
    pdfDonut(doc, x0 + 18, y + 38, 16, parts);
    parts.forEach((p, i) => {
      const c = hexToRgb(p.color);
      doc.setFillColor(c[0], c[1], c[2]); doc.rect(x0 + 40, y + 28 + i * 7, 3.5, 3.5, "F");
      doc.setFont("helvetica", "normal"); doc.setFontSize(9); doc.setTextColor(55, 65, 81);
      doc.text(p.label + ": " + p.value + " (" + Math.round(total ? p.value / total * 100 : 0) + "%)", x0 + 46, y + 31 + i * 7);
    });
  };
  drawChart("Turnover intention categories", catParts, M);
  drawChart("Retention priority", prioParts, M + (W - 2 * M) / 2);
  y += 62;
  doc.setFont("helvetica", "normal"); doc.setFontSize(8.5); doc.setTextColor(107, 114, 128);
  doc.text(doc.splitTextToSize("Retention priority looks at the chance of High turnover intention and the job level. A higher job level gives a higher priority.", W - 2 * M), M, y);
  y += 10;

  // Topics (bar chart: bar length = employees, colour = turnover intention group)
  const g = groupTopics || {};
  const ensure = need => { if (y + need > 280) { doc.addPage(); y = 20; } };
  ensure(40);
  heading("Common topics in this group", y);
  y += 6;
  const lgx = [["Low", COLORS.Low], ["Medium", COLORS.Medium], ["High", COLORS.High]];
  lgx.forEach((p, i) => {
    const c = hexToRgb(p[1]);
    doc.setFillColor(c[0], c[1], c[2]); doc.rect(M + i * 22, y - 2.6, 3.5, 3.5, "F");
    doc.setFont("helvetica", "normal"); doc.setFontSize(8.5); doc.setTextColor(55, 65, 81);
    doc.text(p[0], M + i * 22 + 5, y);
  });
  doc.setTextColor(107, 114, 128);
  doc.text("Bar length = number of employees. Colour = turnover intention group.", M + 70, y);
  y += 7;
  [["Dislikes", g.Dislikes], ["Likes", g.Likes]].forEach(pair => {
    const name = pair[0], groups = pair[1];
    ensure(24);
    doc.setFont("helvetica", "bold"); doc.setFontSize(10); doc.setTextColor(31, 41, 55);
    doc.text(name + " comments", M, y);
    y += 5;
    if (!groups || !groups.length) {
      doc.setFont("helvetica", "normal"); doc.setFontSize(9); doc.setTextColor(107, 114, 128);
      doc.text("No topics can be shown. At least 10 employees with a " + name + " comment are needed.", M, y + 2);
      y += 9;
      return;
    }
    const stats = topicStats(groups);
    const max = Math.max.apply(null, stats.map(t => t.count));
    const barX = M + 52, barW = 85;
    stats.forEach(t => {
      ensure(14);
      doc.setFont("helvetica", "normal"); doc.setFontSize(8.5); doc.setTextColor(31, 41, 55);
      doc.text(doc.splitTextToSize(pdfText(t.name), 50)[0], M, y + 3);
      doc.setFillColor(233, 237, 242); doc.rect(barX, y, barW, 4, "F");
      let x = barX;
      const total = (t.count / max) * barW;
      const segs = t.hasMix ? [["Low", COLORS.Low], ["Medium", COLORS.Medium], ["High", COLORS.High]] : [["Low", "#3B82C4"]];
      segs.forEach(sg => {
        const n = t.hasMix ? t.mix[sg[0]] : t.count;
        if (!n) return;
        const w = (n / t.count) * total, c = hexToRgb(sg[1]);
        doc.setFillColor(c[0], c[1], c[2]); doc.rect(x, y, w, 4, "F");
        x += w;
      });
      doc.setTextColor(107, 114, 128);
      doc.text(t.count + " (" + Math.round(t.count / t.total * 100) + "%)", barX + barW + 3, y + 3);
      doc.setFont("helvetica", "italic"); doc.setFontSize(7.5);
      const ex = "Example: \"" + pdfText(t.example) + "\"";
      doc.text(doc.splitTextToSize(ex, W - 2 * M - 4)[0], M + 2, y + 8);
      y += 12;
    });
    topicInsight(name, stats).forEach(line => {
      const wrapped = doc.splitTextToSize(pdfText(line), W - 2 * M);
      ensure(wrapped.length * 4 + 2);
      doc.setFont("helvetica", "normal"); doc.setFontSize(9); doc.setTextColor(55, 65, 81);
      doc.text(wrapped, M, y + 2);
      y += wrapped.length * 4 + 2;
    });
    y += 4;
  });
  ensure(8);
  doc.setFont("helvetica", "normal"); doc.setFontSize(8.5); doc.setTextColor(107, 114, 128);
  doc.text("These topics come only from the comments in this upload.", M, y + 2);

  // Employee table (highest priority first)
  doc.addPage();
  heading("Employees (highest priority first)", 20);
  const order = batchResults.map((_, i) => i).sort((a, b) => (batchResults[b].srpi || 0) - (batchResults[a].srpi || 0));
  doc.autoTable({
    startY: 25, margin: { left: M, right: M },
    head: [["Employee", "Job title", "Place", "Turnover intention", "Chance of High", "Priority", "Job level", "Note"]],
    body: order.map(i => {
      const e = batchEmployees[i], r = batchResults[i];
      return [pdfText(e.id), pdfText(e.title || "-"), pdfText(e.place || "-"), r.category,
        pct((r.probabilities || {}).High || 0), r.priority, pdfText(r.job_level_name || "-"),
        r.swapped ? "Likes and Dislikes switched" : ""];
    }),
    styles: { fontSize: 8, cellPadding: 1.8 }, headStyles: { fillColor: navy },
    columnStyles: { 0: { cellWidth: 26 }, 4: { cellWidth: 18 }, 6: { cellWidth: 20 } },
    didParseCell: data => {
      if (data.section !== "body") return;
      const col = data.column.index;
      if (col === 3 || col === 5) {
        const key = data.cell.raw;
        if (COLORS[key]) { data.cell.styles.textColor = hexToRgb(COLORS[key]); data.cell.styles.fontStyle = "bold"; }
      }
    }
  });

  // Page numbers
  const pages = doc.getNumberOfPages();
  for (let p = 1; p <= pages; p++) {
    doc.setPage(p);
    doc.setFont("helvetica", "normal"); doc.setFontSize(8); doc.setTextColor(150, 150, 150);
    doc.text("Page " + p + " of " + pages, W - M, 290, { align: "right" });
  }
  return doc;
}

function downloadReport() {
  if (!batchResults.length) return;
  if (!window.jspdf || !window.jspdf.jsPDF || !window.jspdf.jsPDF.API.autoTable) {
    showError("The PDF tool could not be loaded. Please check the internet connection and refresh the page.");
    return;
  }
  try {
    buildReportPdf().save("turnover-report-" + new Date().toISOString().slice(0, 10) + ".pdf");
  } catch (err) {
    showError("The report could not be created. Please try again.");
  }
}

/* ---------- The card that opens with the More button ---------- */
function openModal() {
  $("modal").classList.remove("hidden");
  document.body.classList.add("modal-open");
  showList();
}

function closeModal() {
  $("modal").classList.add("hidden");
  document.body.classList.remove("modal-open");
}

function showList() {
  $("detailView").classList.add("hidden");
  $("listView").classList.remove("hidden");
  $("modalTitle").textContent = "Employee results";
  renderEmployeeList();
}

/* The list: filter by employee, intention and priority. Gemini is not called here. */
function renderEmployeeList() {
  const query = $("fSearch").value.trim().toLowerCase();
  const category = $("fCategory").value;
  const priority = $("fPriority").value;

  // Search by ID or name (also matches the job title), together with the two filters
  const indexes = batchEmployees.map((_, i) => i).filter(i => {
    const emp = batchEmployees[i];
    const text = (emp.id + " " + (emp.title || "")).toLowerCase();
    return (!query || text.includes(query)) &&
      (category === "all" || batchResults[i].category === category) &&
      (priority === "all" || batchResults[i].priority === priority);
  });
  // Highest priority score first
  indexes.sort((a, b) => (batchResults[b].srpi || 0) - (batchResults[a].srpi || 0));

  $("listCount").textContent = indexes.length + " of " + batchEmployees.length + " employees. Sorted by priority score.";

  if (indexes.length === 0) {
    $("employeeList").innerHTML = '<p class="muted empty-list">No employee matches these filters.</p>';
    return;
  }

  $("employeeList").innerHTML = indexes.map(i => {
    const emp = batchEmployees[i];
    const r = batchResults[i];
    return '<div class="emp-row">' +
      '<div class="emp-info"><b>' + esc(emp.id) + '</b>' +
      '<span class="meta">' + esc(emp.title || "No title") + ' &middot; ' + esc(emp.place || "No place") + '</span>' +
      (r.swapped ? '<span class="tag-swap">Likes and Dislikes switched</span>' : '') + '</div>' +
      '<div class="emp-badges">' + badge(r.category) + prioBadge(r.priority || "Low") + '</div>' +
      '<button type="button" class="btn btn-small btn-detail" data-detail="' + i + '">View detail &rarr;</button></div>';
  }).join("");

  $("employeeList").querySelectorAll(".emp-row").forEach(row => {
    const btn = row.querySelector("[data-detail]");
    row.addEventListener("click", () => showDetail(Number(btn.dataset.detail)));   // the whole row opens the detail
  });
}

/* Detail of one employee. Gemini is asked here, only the first time this employee is opened. */
function showDetail(i) {
  const emp = batchEmployees[i];
  const r = batchResults[i];
  requestAi(emp, r);

  $("listView").classList.add("hidden");
  $("detailView").classList.remove("hidden");
  $("modalTitle").textContent = emp.id;
  $("detailBody").innerHTML = resultBlock(emp, r, false);
  $("modal").querySelector(".modal-card").scrollTop = 0;
}

initPredictPage();
