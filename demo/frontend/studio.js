import {$, fingerprint, labels, makeProfile, markedText, option, rankings} from "./core.js";
import {bindIO} from "./io.js";
import {createPlayer} from "./motion.js";
import {escape, fixed, optionLabel, scenes} from "./pipeline.js";

const state = {
  view:"io", output:"scores", scope:"all", brush:"head", profiles:new Map(), pending:null, message:"",
  cardId:null, traceId:null, relation:null, branch:0, coordinate:0, token:0,
};
const post = (type, data = {}) => window.parent.postMessage({isStreamlitMessage:true,type,...data}, location.origin);
const selectedCard = id => state.profile.cards.find(card => card.id === id);
const rank = (trace, projection = state.profile.projection) => rankings(
  trace,state.profile.candidates,state.profile.alpha,state.study.alpha,projection);
let renderIO, lastHeight;
const player = createPlayer(scenes.length, () => drawPipeline());

function resize() {
  let height = window.innerHeight;
  try { height = Math.floor(window.parent.innerHeight - Math.max(0,window.frameElement?.getBoundingClientRect().top || 0)); }
  catch { /* Streamlit proxies can isolate the iframe origin. */ }
  if (lastHeight !== height) post("streamlit:setFrameHeight",{height});
  lastHeight = height;
}

function configureProfile(domain) {
  if (!state.profiles.has(domain)) state.profiles.set(domain,makeProfile(state.study,domain));
  state.profile = state.profiles.get(domain);
  state.cardId = state.profile.cards[0].id;
  state.traceId = null;
  state.message = "";
  $("picker").hidden = true;
  $("toggle-picker").setAttribute("aria-expanded","false");
  $("candidate-search").value = "";
  if (state.view === "pipeline") {
    openTrace(state.cardId);
  } else refresh();
}

function renderInspector(c, step, ranked) {
  const controls = [];
  if ([2,5,6,7].includes(step)) {
    controls.push(`<label for="relation">Ứng viên</label><select id="relation">${labels([...state.profile.candidates],state.relation)}</select>`);
  }
  if ([2,5].includes(step)) {
    controls.push(`<label for="branch">Nhánh</label><select id="branch">${["Context","Head","Tail"].map((label,i) =>
      option(i,label,i===state.branch)).join("")}</select>`);
  }
  if (step === 3) {
    controls.push(`<label for="token">WordPiece</label><select id="token">${c.trace.pieces.map((value,i) =>
      option(i,`${i} · ${value}`,i===state.token)).join("")}</select>`);
    controls.push(`<label for="coordinate">Tọa độ</label><select id="coordinate">${Array.from({length:8},(_,i) =>
      option(i,`Chiều ${i}`,i===state.coordinate)).join("")}</select>`);
  }
  $("inspectors").innerHTML = controls.join("");
  const relation = ranked.find(item => item.label === state.relation) || ranked[0];
  const metrics = step >= 5 ? `<dl>${["Context","Head","Tail"].map((name,i) =>
    `<div class="${["ctx","head","tail"][i]}"><dt>${name}</dt><dd class="mono">${fixed(relation.parts[i])}</dd></div>`).join("")}
      <div><dt>Điểm tổng</dt><dd class="mono">${fixed(relation.score)}</dd></div></dl>`
    : `<dl><div><dt>WordPiece</dt><dd class="mono">${c.trace.pieces.length}</dd></div>
      <div><dt>Ứng viên</dt><dd class="mono">${ranked.length}</dd></div>
      <div><dt>Phép chiếu</dt><dd>${state.profile.projection ? "Bật" : "Tắt"}</dd></div></dl>`;
  $("inspector-summary").innerHTML = `<p class="muted">${step >= 5 ? "Ứng viên đang soi" : "Dẫn đầu"}</p>
    <strong>${escape(optionLabel(step >= 5 ? relation.label : ranked[0].label))}</strong>${metrics}`;
}

function drawPipeline({focusId = "",keepScroll = false} = {}) {
  const row = selectedCard(state.traceId);
  if (!row?.published) return;
  const c = {...row.published,gold:row.gold};
  const step = player.step;
  const [_,title,caption,reference,render] = scenes[step];
  const {scores,ranked} = rank(c);
  if (!state.profile.candidates.has(state.relation)) state.relation = ranked[0].label;
  $("scene-title").textContent = title;
  $("scene-caption").textContent = caption;
  $("scene-ref").textContent = step === 0 ? c.source : reference;
  const number = state.profile.cards.indexOf(row)+1;
  $("pipeline-context").innerHTML = `<small class="mono">E${number}</small> <span>${markedText(c)}</span>`;
  $("shelf-cards").innerHTML = state.profile.cards.filter(item => item.published).map(item =>
    `<button type="button" data-shelf="${item.id}" aria-pressed="${state.traceId===item.id}">
      <span class="mono">E${state.profile.cards.indexOf(item)+1}</span> <span>${markedText(item.published)}</span></button>`).join("");
  renderInspector(c,step,ranked);
  const scene = $("scene");
  const scroll = scene.scrollTop;
  scene.innerHTML = '<p class="scene-prompt">Bấm Phát để xem bước này.</p>' + render({
    c,t:c.trace,label:state.relation,protos:state.study.bank[state.relation],
    tokenIndex:state.token,coordinate:state.coordinate,branch:state.branch,
    useProjection:state.profile.projection,alpha:state.profile.alpha,scores,ranked,
    projectionWinners:step === 4 ? [rank(c,true).ranked[0],rank(c,false).ranked[0]] : null,
  });
  scene.scrollTop = keepScroll ? scroll : 0;
  [...$("steps").children].forEach((button,index) => {
    if (index === step) button.setAttribute("aria-current","step");
    else button.removeAttribute("aria-current");
  });
  player.bindScene();
  if (focusId) $(focusId)?.focus();
}

function refresh() {
  const trace = selectedCard(state.traceId)?.published;
  $("mode").textContent = state.view === "pipeline" && trace?.mode === "live" ? "Checkpoint · trực tiếp"
    : state.profile.cards.some(card => card.active && card.published?.mode === "live") && state.view === "io"
      ? "Checkpoint + trace đã ghi" : "Checkpoint · trace đã ghi";
  $("io").hidden = state.view !== "io";
  $("pipeline").hidden = state.view !== "pipeline";
  document.querySelectorAll("[data-view]").forEach(button =>
    button.setAttribute("aria-pressed", String(button.dataset.view===state.view)));
  $("case").value = state.profile.domain;
  renderIO();
  if (state.view === "pipeline") drawPipeline();
}

function openTrace(id, label, play = false) {
  if (state.pending) return;
  const item = selectedCard(id);
  if (!item?.published) {
    state.message = "Chạy suy luận cho câu này trước khi mở pipeline.";
    refresh();
    return;
  }
  player.stop();
  state.view = "pipeline";
  state.traceId = id;
  state.cardId = id;
  state.relation = label || rank(item.published).ranked[0].label;
  const attention = item.published.trace.attention;
  state.token = attention.indexOf(Math.max(...attention));
  player.go(label && !play ? 5 : 0);
  refresh();
  if (play) player.start("pipeline");
}

function run(play) {
  if (state.pending) return;
  const cards = state.profile.cards.filter(card => card.active);
  const focus = cards.find(card => card.id === state.cardId) || cards[0];
  if (!$("raw-editor").hidden) state.message = "Chọn Áp dụng câu để lưu nội dung đang sửa.";
  else if (!focus) state.message = "Bật ít nhất một câu trong hồ sơ.";
  else if (cards.some(c => !c.head || !c.tail)) state.message = "Đánh dấu HEAD và TAIL cho mọi câu đang bật.";
  else if (cards.every(c => c.saved === fingerprint(c))) {
    state.message = "Đã cập nhật bảng điểm từ trace của các câu đang bật.";
    refresh();
    if (play) openTrace(focus.id,null,true);
    return;
  } else {
    const id = crypto.randomUUID();
    state.pending = {id,play,focus:focus.id};
    state.message = "Đang xử lý hồ sơ…";
    refresh();
    post("streamlit:setComponentValue",{dataType:"json",value:{
      id,action:"run",config:{domain:state.profile.domain,cards:cards.map(card => ({
        id:card.id,sentence:card.sentence.join(" "),head:card.head,tail:card.tail,
      }))},
    }});
    return;
  }
  refresh();
}

function receive(response) {
  if (!state.pending || response?.id !== state.pending.id) return;
  const {play,focus} = state.pending;
  state.pending = null;
  if (response.error) {
    state.message = response.error;
    refresh();
    return;
  }
  for (const [id, item] of Object.entries(response.cases)) {
    const card = selectedCard(id);
    card.published = item.mode === "replay" ? state.study.cases.find(c => c.id===item.base) : item.case;
    card.saved = fingerprint(card);
  }
  state.message = `Đã chấm ${Object.keys(response.cases).length} câu.`;
  refresh();
  if (play) openTrace(focus,null,true);
}

function initialize(study) {
  state.study = study;
  renderIO = bindIO(state,{refresh,rank,openTrace,run});
  $("case").innerHTML = Object.keys(study.domains).map(domain =>
    option(domain,domain === "nyt" ? "NYT · Tin tức" : "PubMed · Y sinh")).join("");
  $("steps").innerHTML = scenes.map(([label,title],i) => `<button type="button" data-step="${i}" title="${title}">
    <span class="mono">${String(i+1).padStart(2,"0")}</span><span>${label}</span></button>`).join("");
  $("provenance").textContent = `Encoder mô tả ${study.description_model}. SHA-256 của các tensor checkpoint: ${study.checkpoint_sha256}.`;
  $("case").onchange = event => { if (!state.pending) configureProfile(event.target.value); };
  document.querySelectorAll("[data-view]").forEach(button => button.onclick = () => {
    if (state.pending || button.dataset.view === state.view) return;
    if (button.dataset.view === "pipeline") {
      const row = selectedCard(state.cardId);
      openTrace(row?.published ? row.id : state.profile.cards.find(card => card.active && card.published)?.id);
    } else {
      player.stop();
      state.view = "io";
      refresh();
    }
  });
  $("steps").onclick = event => {
    const button = event.target.closest("[data-step]");
    if (button) { player.stop(); player.go(Number(button.dataset.step)); }
  };
  $("inspectors").onchange = event => {
    const {id,value} = event.target;
    state[id] = id === "relation" ? value : Number(value);
    drawPipeline({focusId:id,keepScroll:true});
  };
  $("scene").onclick = event => {
    const element = event.target.closest("[data-token],[data-relation]");
    if (!element) return;
    if (element.dataset.token !== undefined) {
      state.token = Number(element.dataset.token);
      drawPipeline({keepScroll:true});
      $("scene").querySelector(`[data-token="${state.token}"]`)?.focus({preventScroll:true});
    } else openTrace(state.traceId,element.dataset.relation);
  };
  $("shelf-cards").onclick = event => {
    const target = event.target.closest("[data-shelf]");
    if (target) openTrace(target.dataset.shelf);
  };
  $("appendix").onclick = () => { player.stop(); $("appendix-dialog").showModal(); };
  document.querySelectorAll("[data-close]").forEach(button => button.onclick = () => button.closest("dialog").close());
  $("fullscreen").onclick = () => {
    const task = document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    task.catch(() => {
      $("fullscreen").title = "Trình duyệt hiện không cho phép chế độ toàn màn hình";
      $("fullscreen").setAttribute("aria-label",$("fullscreen").title);
    });
  };
  $("export").onclick = () => {
    const profile = state.profile;
    const payload = {
      domain:profile.domain, alpha:profile.alpha, projection:profile.projection,
      candidates:[...profile.candidates], seed:study.seed, checkpoint_sha256:study.checkpoint_sha256,
      results:profile.cards.filter(c => c.active && c.published).map(card => ({
        id:card.id, gold:card.gold, mode:card.published.mode || "replay",
        sentence:card.published.sentence, head:card.published.head, tail:card.published.tail,
        source:card.published.source, ranking:rank(card.published).ranked,
      })),
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:"application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = `re-matching-${profile.domain}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url),1000);
  };
  configureProfile(Object.keys(study.domains)[0]);
  $("studio").setAttribute("aria-busy","false");
}

window.addEventListener("message", event => {
  if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
  const {study,response,live} = event.data.args;
  state.live = live;
  if (!state.study) initialize(study);
  receive(response);
  resize();
});
window.addEventListener("resize",resize);
document.addEventListener("fullscreenchange",resize);
try { window.parent.addEventListener("resize",resize); } catch { /* Cross-origin host. */ }
post("streamlit:componentReady",{apiVersion:1});
resize();
