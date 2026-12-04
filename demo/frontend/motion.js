import {$} from "./core.js";

export function createPlayer(sceneCount, onStep) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const seconds = 2.7;
  let step = 0, phase = 1, playback = null, frame = 0, targets = [];

  function sync() {
    const progress = reduced.matches && playback ? 1 : phase;
    for (const {element,start,duration} of targets) {
      const part = Math.max(0, Math.min(1, (progress-start)/duration));
      element.style.setProperty("--progress", part);
      element.classList.toggle("revealed", part >= .55);
    }
    $("position").textContent = `${String(step+1).padStart(2,"0")} / ${String(sceneCount).padStart(2,"0")}`;
    $("scrub").value = step*100 + Math.round(phase*99);
    $("scrub").setAttribute("aria-valuetext", `Bước ${step+1} trong ${sceneCount}, ${Math.round(phase*100)}%`);
    $("play").textContent = playback ? "Ⅱ Dừng" : "▶ Phát";
    $("play").setAttribute("aria-label", playback ? "Dừng phát" : "Phát pipeline");
    $("previous").disabled = step === 0;
    $("next").disabled = step === sceneCount-1;
  }

  function bindScene() {
    targets = [...$("scene").querySelectorAll("[data-phase]")].map(element => {
      const [start,duration] = element.dataset.phase.split(",").map(Number);
      return {element,start,duration};
    });
    sync();
  }

  function stop() {
    playback = null;
    cancelAnimationFrame(frame);
    sync();
  }

  function go(index, progress = 1, force = false) {
    const changed = index !== step;
    step = index;
    phase = progress;
    if (changed || force) onStep(step);
    sync();
  }

  function start(mode) {
    stop();
    playback = {mode,last:performance.now()};
    if (mode === "step" || phase === 1) go(mode === "pipeline" && step === sceneCount-1 ? 0 : step,0);
    sync();
    function tick(now) {
      if (!playback) return;
      const delta = Math.max(0,Math.min(now-playback.last,120));
      playback.last = now;
      const progress = phase + delta/(1000*seconds)*Number($("speed").value);
      if (progress >= 1) {
        if (playback.mode === "step" || step === sceneCount-1) {
          phase = 1;
          stop();
          return;
        }
        go(step+1,progress-1);
      } else {
        phase = progress;
        sync();
      }
      frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  }

  $("play").onclick = () => playback ? stop() : start("pipeline");
  $("replay").onclick = () => start("step");
  $("previous").onclick = () => { stop(); go(Math.max(0,step-1)); };
  $("next").onclick = () => { stop(); go(Math.min(sceneCount-1,step+1)); };
  $("scrub").max = sceneCount*100-1;
  $("scrub").oninput = event => {
    const value = Number(event.target.value);
    stop();
    go(Math.floor(value/100),(value%100)/99);
  };
  return {go,start,stop,bindScene,get step() { return step; }};
}
