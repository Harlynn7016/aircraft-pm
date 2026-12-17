(function () {
  const $ = id => document.getElementById(id);
  let timer = null, last = null, seq = 0;

  function show(prefix, r) {
    $(prefix + "-status").className = "badge " + r.status;
    $(prefix + "-status").textContent = r.status;
    setText(prefix + "-rul", fmt(r.predicted_rul) + " cycles");
    setText(prefix + "-prob", pct(r.failure_probability));
  }

  function drawSeries() {
    if (!last) return;
    const name = $("w-sensor").value;
    const meta = last.sensor_meta.find(m => m.name === name);
    drawChart("c-whatif", {
      type: "line",
      data: { labels: last.cycles, datasets: [
        { label: "As observed", data: last.series[name].baseline, borderColor: COLORS.grey, borderWidth: 2, pointRadius: 0, tension: 0.15 },
        { label: "With injected fault", data: last.series[name].scenario, borderColor: COLORS.red, borderWidth: 2, pointRadius: 0, tension: 0.15 },
      ] },
      options: { scales: { x: { title: { display: true, text: "Cycle" } }, y: { title: { display: true, text: meta.unit } } } },
    });
  }

  async function run() {
    const mySeq = ++seq;
    try {
      const res = await postJSON("/api/whatif", {
        engine_id: Number($("w-engine").value), cycle: Number($("w-cycle").value),
        mode: $("w-mode").value, severity: Number($("w-sev").value),
      });
      if (mySeq !== seq) return;               // a newer request superseded this one
      clearError();
      last = res;
      show("b", res.baseline); show("s", res.scenario);
      setText("s-comp", res.scenario.likely_component
        ? `${res.scenario.likely_component} (${pct(res.scenario.component_confidence, 0)})` : "None detected");
      setText("s-reco", res.scenario.recommendation);
      if (!$("w-sensor").options.length) {
        $("w-sensor").innerHTML = res.sensor_meta.map(m => `<option value="${m.name}">${m.label} (${m.unit})</option>`).join("");
        $("w-sensor").value = "vibration";
      }
      drawSeries();
    } catch (e) { if (mySeq === seq) showError(e.message); }
  }
  const schedule = () => { clearTimeout(timer); timer = setTimeout(run, 150); };

  async function loadEngine() {
    try {
      const info = await api(`/api/engine/${$("w-engine").value}/length`);
      const cyc = $("w-cycle");
      cyc.min = info.min_cycle; cyc.max = info.cycles;
      cyc.value = Math.max(info.min_cycle, Math.floor(info.cycles * 0.6));   // start mid-life so the baseline is usually healthy
      setText("w-cycle-val", cyc.value);
      clearError();
      run();
    } catch (e) { showError(e.message); }
  }

  $("w-engine").addEventListener("change", loadEngine);
  $("w-cycle").addEventListener("input", () => { setText("w-cycle-val", $("w-cycle").value); schedule(); });
  $("w-mode").addEventListener("change", () => {
    if ($("w-mode").value !== "none" && Number($("w-sev").value) === 0) { $("w-sev").value = 1; setText("w-sev-val", "1.0"); }
    schedule();
  });
  $("w-sev").addEventListener("input", () => { setText("w-sev-val", Number($("w-sev").value).toFixed(1)); schedule(); });
  $("w-sensor").addEventListener("change", drawSeries);
  $("whatif-form").addEventListener("submit", ev => ev.preventDefault());
  loadEngine();
})();
