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

function summaryInner(r) {
  const ai = aiState.get(r) || { state: "none" };
  if (ai.state === "pending") return '<p class="ai-status">Writing the explanation...</p>';
  if (ai.state === "done") {
    return paragraphs(ai.lines) + '<p class="ai-note">This summary was written automatically from the results above.</p>';
  }
  const standard = paragraphs(Array.isArray(r.summary) ? r.summary : []);
  return standard;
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

/* One full result block (input + category + chart + field description + summary) */
function resultBlock(emp, r, openHelp) {
  return inputBox(emp) +
    '<div class="result-grid" style="margin-top:18px">' +
      '<div class="sub-box">' +
        '<h4>Turnover intention category</h4>' +
        '<div class="category-big">' + badge(r.category) +
        '<p class="score-text">Chance of this group: ' + pct(r.score) + '</p>' +
        '<div class="meter"><i style="width:' + pct(r.score) + ';background:' + meterColor(r.category) + '"></i></div></div>' +
        '<div class="priority-box"><h4>Retention priority</h4>' + prioBadge(r.priority || "Low") +
        '<p class="muted">Based on the chance of High turnover intention (' + pct((r.probabilities || {}).High || 0) + ') and the job level (' +
        esc((r.job_level_name || "").toLowerCase()) + '). A higher priority means this employee should be discussed first.</p></div>' +
      '</div>' +
      '<div class="sub-box"><h4>Why this result</h4>' + shapChart(r.shap) + fieldHelp(r.shap, openHelp) + '</div>' +
    '</div>' +
    '<div class="sub-box" style="margin-top:18px"><h4>Summary</h4>' +
      '<div data-summary-rid="' + rid(r) + '">' + summaryInner(r) + '</div></div>';
}

function showError(msg) {
  const el = $("errorMsg");
  el.textContent = msg;
  el.classList.remove("hidden");
}
function clearError() { $("errorMsg").classList.add("hidden"); }

function setLoading(on) {
  $("loading").classList.toggle("hidden", !on);
  if (on) $("results").classList.add("hidden");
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
  $("modalClose").addEventListener("click", closeModal);
  $("modal").addEventListener("click", e => { if (e.target === $("modal")) closeModal(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("modal").classList.contains("hidden")) closeModal(); });
  $("detailBack").addEventListener("click", showList);
  ["fEmployee", "fCategory", "fPriority"].forEach(id => $(id).addEventListener("change", renderEmployeeList));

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

  setLoading(true);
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
      resultBlock(emp, r, true) + '</div>';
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
  setLoading(true);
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

  $("distBars").innerHTML =
    barRow("Low", counts.Low, total, "var(--low)") +
    barRow("Medium", counts.Medium, total, "var(--mid)") +
    barRow("High", counts.High, total, "var(--high)");

  $("prioBars").innerHTML =
    barRow("High priority", prio.High, total, "var(--high)") +
    barRow("Moderate priority", prio.Moderate, total, "var(--mid)") +
    barRow("Low priority", prio.Low, total, "var(--low)");

  const section = (title, groups) => {
    const body = groups && groups.length
      ? groups.map(g =>
          barRow(g.name, g.count, g.total) +
          '<p class="topic-example">Example: &ldquo;' + esc(g.example) + '&rdquo;</p>').join("")
      : '<p class="muted">No topics can be shown. At least 10 employees with a ' + title + ' comment are needed.</p>';
    return '<h4 class="topic-title">' + title + ' comments</h4>' + body;
  };

  const g = groupTopics || {};
  $("topicBars").innerHTML = section("Dislikes", g.Dislikes) + section("Likes", g.Likes) +
    '<p class="muted topic-note">These topics come only from the comments in this upload. A different file can give different topics.</p>';
}

function fillFilter() {
  const sel = $("fEmployee");
  let html = '<option value="all">All employees (' + batchEmployees.length + ')</option>';
  batchEmployees.forEach((emp, i) => {
    html += '<option value="' + i + '">' + esc(emp.id) + (emp.title ? " - " + esc(emp.title) : "") + '</option>';
  });
  sel.innerHTML = html;
  $("fCategory").value = "all";
  $("fPriority").value = "all";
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
  const who = $("fEmployee").value;
  const category = $("fCategory").value;
  const priority = $("fPriority").value;

  // A chosen employee replaces the other two filters
  $("fCategory").disabled = who !== "all";
  $("fPriority").disabled = who !== "all";

  let indexes = batchEmployees.map((_, i) => i);
  if (who !== "all") {
    indexes = [Number(who)];
  } else {
    indexes = indexes.filter(i =>
      (category === "all" || batchResults[i].category === category) &&
      (priority === "all" || batchResults[i].priority === priority));
  }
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
      '<span class="meta">' + esc(emp.title || "No title") + ' &middot; ' + esc(emp.place || "No place") + '</span></div>' +
      '<div class="emp-badges">' + badge(r.category) + prioBadge(r.priority || "Low") + '</div>' +
      '<button type="button" class="btn btn-small" data-detail="' + i + '">Detail</button></div>';
  }).join("");

  $("employeeList").querySelectorAll("[data-detail]").forEach(btn =>
    btn.addEventListener("click", () => showDetail(Number(btn.dataset.detail))));
}

/* Detail of one employee. Gemini is asked here, only the first time this employee is opened. */
function showDetail(i) {
  const emp = batchEmployees[i];
  const r = batchResults[i];
  requestAi(emp, r);

  $("listView").classList.add("hidden");
  $("detailView").classList.remove("hidden");
  $("modalTitle").textContent = emp.id;
  $("detailBody").innerHTML = resultBlock(emp, r, true);
  $("modal").querySelector(".modal-card").scrollTop = 0;
}

initPredictPage();
