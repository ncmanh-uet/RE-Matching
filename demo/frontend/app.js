import {chips, escape, fixed, optionLabel, scenes} from "./scenes.js";

const $ = id => document.getElementById(id);
const state = {
  study:null, current:null, selection:new Set(), relation:null, branch:0,
  alpha:.33, projection:true, step:0, progress:1, playback:null, frame:0,
  coordinate:0, token:0, pending:null,
};
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const stepDuration = 2700;
const post = (type, data = {}) => window.parent.postMessage({isStreamlitMessage:true, type, ...data}, location.origin);
let phaseTargets = [];

function resize() {
  let height = window.innerHeight;
  try { height = window.parent.innerHeight; } catch { /* Streamlit may run behind an iframe proxy. */ }
  post("streamlit:setFrameHeight", {height});
}

function rankings(useProjection = state.projection) {
  const f = Math.fround;
  const scores = [...state.selection].map(label => {
    const saved = state.current.scores[label];
    const parts = [saved.cosines[useProjection ? 0 : 3], ...saved.cosines.slice(1, 3)];
    const weights = [1 - 2 * state.alpha, state.alpha, state.alpha];
    const contributions = parts.map((value, i) => f(value * f(weights[i])));
    const score = useProjection && state.alpha === state.study.alpha
      ? saved.score : f(f(contributions[0] + contributions[1]) + contributions[2]);
    return {label, parts, contributions, score};
  });
  return {scores, ranked:[...scores].sort((a,b) => b.score - a.score)};
}

function option(value, text, selected = false) {
  return `<option value="${escape(value)}"${selected ? " selected" : ""}>${escape(text)}</option>`;
}

function renderInspectors() {
  const {step, relation, branch, current, token, coordinate} = state;
  const inspectors = [];
  if ([2,5,6].includes(step)) {
    inspectors.push(`<select id="relation" aria-label="Quan hệ đang soi">${[...state.selection].map(label =>
      option(label, optionLabel(label), label === relation)).join("")}</select>`);
  }
  if ([2,5].includes(step)) {
    inspectors.push(`<select id="branch" aria-label="Nhánh đang soi">${["Context","Head","Tail"].map((label,i) =>
      option(i, label, i === branch)).join("")}</select>`);
  }
  if (step === 3) {
    inspectors.push(`<select id="token" aria-label="WordPiece đang soi">${current.trace.pieces.map((value,i) =>
      option(i, `${i} · ${value}`, i === token)).join("")}</select>`);
    inspectors.push(`<select id="coordinate" aria-label="Tọa độ hidden state">${Array.from({length:8},(_,i) =>
      option(i, `Chiều ${i}`, i === coordinate)).join("")}</select>`);
  }
  $("inspectors").innerHTML = inspectors.join("");
}

function draw({keepScroll = false, focusId = ""} = {}) {
  if (!state.current) return;
  const [_, title, caption, reference, render] = scenes[state.step];
  const t = state.current.trace;
  const {scores, ranked} = rankings();
  const showExperiment = !state.projection || state.alpha !== state.study.alpha ||
    [...state.selection].join("|") !== state.current.candidates.join("|");
  $("mode").textContent = [
    state.current.mode === "live" ? "Checkpoint · trực tiếp" : "Checkpoint · trace đã ghi",
    showExperiment ? "Thử nghiệm" : null,
  ].filter(Boolean).join(" / ");
  $("mode").classList.toggle("experiment", showExperiment);
  $("scene-title").textContent = title;
  $("scene-caption").textContent = caption;
  $("scene-ref").textContent = state.step === 0 ? state.current.source : reference;
  $("case").value = state.current.id;
  renderInspectors();
  const scene = $("scene");
  const scroll = scene.scrollTop;
  scene.innerHTML = render({
    c:state.current, t, label:state.relation, protos:state.study.bank[state.relation],
    tokenIndex:state.token, coordinate:state.coordinate, branch:state.branch,
    useProjection:state.projection, alpha:state.alpha, scores, ranked,
    projectionWinners:state.step === 4 ? [rankings(true).ranked[0], rankings(false).ranked[0]] : null,
  });
  scene.scrollTop = keepScroll ? scroll : 0;
  phaseTargets = [...scene.querySelectorAll("[data-phase]")].map(element => {
    const [start,duration] = element.dataset.phase.split(",").map(Number);
    return {element,start,duration};
  });
  [...$("steps").children].forEach((button, i) => {
    if (i === state.step) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  $("previous").disabled = state.step === 0;
  $("next").disabled = state.step === scenes.length - 1;
  sync();
  if (focusId) $(focusId)?.focus();
}

function sync() {
  const phase = reducedMotion.matches && state.playback ? 1 : state.progress;
  for (const {element,start,duration} of phaseTargets) {
    const progress = Math.max(0, Math.min(1, (phase - start) / duration));
    element.style.setProperty("--progress", progress);
    element.classList.toggle("revealed", progress >= .55);
  }
  $("position").textContent = `${String(state.step + 1).padStart(2,"0")} / 08`;
  $("scrub").value = state.step * 100 + Math.round(state.progress * 99);
  $("scrub").setAttribute("aria-valuetext", `Bước ${state.step + 1} trong 8, ${Math.round(state.progress * 100)}%`);
  $("play").textContent = state.playback ? "Ⅱ Dừng" : "▶ Phát";
  $("play").setAttribute("aria-label", state.playback ? "Dừng phát" : "Phát pipeline");
}

function stop() {
  state.playback = null;
  cancelAnimationFrame(state.frame);
  sync();
}

function go(step, progress = 1, force = false) {
  const changed = step !== state.step;
  state.step = step;
  state.progress = progress;
  if (changed || force) draw();
  else sync();
}

function start(mode) {
  stop();
  state.playback = {mode, last:performance.now()};
  if (mode === "step" || state.progress === 1) {
    go(mode === "pipeline" && state.step === scenes.length - 1 ? 0 : state.step, 0);
  }
  sync();
  function tick(now) {
    const playback = state.playback;
    if (!playback) return;
    const delta = Math.max(0, Math.min(now - playback.last, 120));
    playback.last = now;
    const progress = state.progress + delta / stepDuration * Number($("speed").value);
    if (progress >= 1) {
      if (playback.mode === "step" || state.step === scenes.length - 1) {
        state.progress = 1;
        stop();
        return;
      }
      go(state.step + 1, progress - 1);
    } else {
      state.progress = progress;
      sync();
    }
    state.frame = requestAnimationFrame(tick);
  }
  state.frame = requestAnimationFrame(tick);
}

function selectCase(value, preserve = false) {
  stop();
  state.current = value;
  state.token = value.trace.attention.indexOf(Math.max(...value.trace.attention));
  if (!preserve) {
    state.selection = new Set(value.candidates);
    state.alpha = state.study.alpha;
    state.projection = true;
    state.branch = 0;
    state.coordinate = 0;
  }
  state.relation = rankings().ranked[0].label;
  go(0, 1, true);
}

function editPreview() {
  const sentence = $("sentence").value.trim();
  const tokens = sentence ? sentence.split(/\s+/u) : [];
  const inSpan = (i, prefix) => $(prefix + "0").value !== "" && $(prefix + "1").value !== ""
    && i >= Number($(prefix + "0").value) && i < Number($(prefix + "1").value);
  $("edit-preview").innerHTML = chips(tokens.slice(0,512), i => {
    const h = inSpan(i,"h"), t = inSpan(i,"t");
    return h && t ? "both" : h ? "head" : t ? "tail" : "neutral";
  });
}

function updateSettings() {
  $("projection").checked = state.projection;
  $("alpha").value = Math.round(state.alpha * 100);
  $("alpha-value").textContent = fixed(state.alpha, 2);
  const best = rankings().ranked[0];
  $("settings-status").textContent = `${state.selection.size} ứng viên · Hạng 1 ${optionLabel(best.label)} · ${fixed(best.score)}`;
}

function listCandidates() {
  $("candidate-options").innerHTML = state.study.domains[state.current.domain].map(label =>
    `<label class="check"><input type="checkbox" value="${escape(label)}"${state.selection.has(label) ? " checked" : ""}> ${escape(optionLabel(label))}</label>`).join("");
  updateSettings();
}

function attach() {
  $("case").innerHTML = state.study.cases.map(c =>
    option(c.id, c.title.includes(c.domain === "nyt" ? "NYT" : "PubMed") ? c.title : `${c.domain.toUpperCase()} · ${c.title}`)).join("");
  $("steps").innerHTML = scenes.map(([label], i) =>
    `<button type="button" data-step="${i}"><span class="mono">${String(i + 1).padStart(2,"0")}</span><span>${label}</span></button>`).join("");
  $("provenance").textContent = `Encoder mô tả ${state.study.description_model}. SHA-256 của các tensor checkpoint dùng khi ghi trace: ${state.study.checkpoint_sha256}.`;
  $("case").onchange = event => selectCase(state.study.cases.find(c => c.id === event.target.value));
  $("steps").onclick = event => {
    const button = event.target.closest("[data-step]");
    if (button) { stop(); go(Number(button.dataset.step)); }
  };
  $("play").onclick = () => state.playback ? stop() : start("pipeline");
  $("replay").onclick = () => start("step");
  $("previous").onclick = () => { stop(); go(Math.max(0,state.step - 1)); };
  $("next").onclick = () => { stop(); go(Math.min(scenes.length - 1,state.step + 1)); };
  $("scrub").oninput = event => {
    const value = Number(event.target.value);
    stop();
    go(Math.floor(value / 100), (value % 100) / 99);
  };
  $("inspectors").onchange = event => {
    const {id,value} = event.target;
    if (id === "relation") state.relation = value;
    if (id === "branch") state.branch = Number(value);
    if (id === "token") state.token = Number(value);
    if (id === "coordinate") state.coordinate = Number(value);
    draw({keepScroll:true, focusId:id});
  };
  $("scene").onclick = event => {
    const chosen = event.target.closest("[data-token],[data-relation]");
    if (!chosen) return;
    const {token, relation} = chosen.dataset;
    if (token !== undefined) {
      state.token = Number(token);
      draw({keepScroll:true});
      $("scene").querySelector(`[data-token="${state.token}"]`)?.focus({preventScroll:true});
    } else if (relation) {
      stop();
      state.relation = relation;
      go(5);
    }
  };
  $("edit").onclick = () => {
    stop();
    const c = state.current;
    $("sentence").value = c.sentence.join(" ");
    [$("h0").value, $("h1").value] = c.head;
    [$("t0").value, $("t1").value] = c.tail;
    $("edit-status").textContent = "";
    editPreview();
    $("edit-dialog").showModal();
  };
  $("edit-form").oninput = editPreview;
  $("restore-input").onclick = () => {
    $("edit-dialog").close();
    selectCase(state.study.cases.find(c => c.id === state.current.id), true);
  };
  $("edit-form").onsubmit = event => {
    event.preventDefault();
    if (state.pending) return;
    state.pending = crypto.randomUUID();
    $("submit-edit").disabled = true;
    $("restore-input").disabled = true;
    $("edit-status").textContent = "Đang chạy BERT trên CPU…";
    const span = prefix => [0,1].map(i => Number($(prefix + i).value));
    post("streamlit:setComponentValue", {dataType:"json", value:{
      id:state.pending, case:state.current.id, sentence:$("sentence").value, head:span("h"), tail:span("t"),
    }});
  };
  $("settings").onclick = () => { stop(); listCandidates(); $("settings-dialog").showModal(); };
  $("settings-dialog").oninput = event => {
    const target = event.target;
    if (target.id === "alpha") state.alpha = Number(target.value) / 100;
    else if (target.id === "projection") state.projection = target.checked;
    else if ($("candidate-options").contains(target)) {
      if (target.checked) state.selection.add(target.value);
      else if (state.selection.size > 1) state.selection.delete(target.value);
      else { target.checked = true; return; }
      if (!state.selection.has(state.relation)) state.relation = rankings().ranked[0].label;
    }
    updateSettings();
    draw({keepScroll:true});
  };
  $("reset").onclick = () => {
    state.alpha = state.study.alpha;
    state.projection = true;
    state.selection = new Set(state.current.candidates);
    if (!state.selection.has(state.relation)) state.relation = rankings().ranked[0].label;
    listCandidates();
    draw({keepScroll:true});
  };
  $("appendix").onclick = () => { stop(); $("appendix-dialog").showModal(); };
  document.querySelectorAll("[data-close]").forEach(button => button.onclick = () => {
    const dialog = button.closest("dialog");
    if (dialog.id !== "edit-dialog" || !state.pending) dialog.close();
  });
  $("edit-dialog").addEventListener("cancel", event => { if (state.pending) event.preventDefault(); });
}

window.addEventListener("message", event => {
  if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
  const {study,response} = event.data.args;
  if (!state.study) {
    state.study = study;
    attach();
    selectCase(response?.case ?? study.cases[0]);
    $("studio").setAttribute("aria-busy", "false");
  }
  if (response?.id && response.id === state.pending) {
    state.pending = null;
    $("submit-edit").disabled = false;
    $("restore-input").disabled = false;
    if (response.error) $("edit-status").textContent = response.error;
    else {
      $("edit-dialog").close();
      selectCase(response.case, true);
    }
  }
  resize();
});

try { window.parent.addEventListener("resize", resize); } catch { window.addEventListener("resize", resize); }
post("streamlit:componentReady", {apiVersion:1});
resize();
