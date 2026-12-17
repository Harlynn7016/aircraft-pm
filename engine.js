(async function () {
  let data = null;

  document.getElementById("engine-select").addEventListener("change", ev => {
    window.location.href = "/engine/" + ev.target.value;
  });

  function drawSensor(name) {
    const meta = data.sensor_meta.find(m => m.name === name);
    drawChart("c-sensor", {
      type: "line",
      data: { labels: data.cycles,
              datasets: [{ label: `${meta.label} (${meta.unit})`, data: data.sensors[name],
                           borderColor: COLORS.blue, backgroundColor: "rgba(47,111,237,.08)", borderWidth: 1.5,
                           pointRadius: 0, fill: true, tension: 0.15 }] },
      options: { scales: { x: { title: { display: true, text: "Cycle" }, ticks: { maxTicksLimit: 10 } } },
                 plugins: { legend: { display: false } } },
    });
  }

  try {
    data = await api("/api/engine/" + window.ENGINE_ID);
    const s = data.summary;
    const st = document.getElementById("e-status");
    st.innerHTML = badge(s.status);
    document.getElementById("kpi-status").className = "kpi s-" + s.status;
    setText("e-rul", fmt(s.predicted_rul));
    setText("e-health", fmt(s.health_index, 0));
    setText("e-prob", pct(s.failure_probability));
    setText("e-cycles", s.cycle);
    setText("e-reco", s.recommendation);
    setText("e-comp", s.likely_component ? `${s.likely_component} (${pct(s.component_confidence, 0)} confidence)` : "No fault pattern detected");

    drawChart("c-rul", {
      type: "line",
      data: { labels: data.pred_cycles, datasets: [
        { label: "Predicted RUL", data: data.pred_rul, borderColor: COLORS.blue, borderWidth: 2, pointRadius: 0, tension: 0.15 },
        { label: "True RUL (simulated)", data: data.true_rul, borderColor: COLORS.grey, borderDash: [6, 4], borderWidth: 2, pointRadius: 0 },
      ] },
      options: { interaction: { mode: "index", intersect: false },
                 scales: { x: { title: { display: true, text: "Cycle" }, ticks: { maxTicksLimit: 10 } },
                           y: { beginAtZero: true, title: { display: true, text: "Remaining cycles (capped at " + 125 + ")" } } } },
    });

    drawChart("c-prob", {
      type: "line",
      data: { labels: data.pred_cycles, datasets: [
        { label: "Failure probability", data: data.fail_prob, borderColor: COLORS.red, backgroundColor: "rgba(229,72,77,.10)", fill: true, borderWidth: 2, pointRadius: 0, tension: 0.15 },
        { label: "Alert level (80%)", data: data.pred_cycles.map(() => 0.8), borderColor: COLORS.amber, borderDash: [5, 5], borderWidth: 1.5, pointRadius: 0 },
      ] },
      options: { scales: { x: { title: { display: true, text: "Cycle" }, ticks: { maxTicksLimit: 10 } }, y: { min: 0, max: 1 } } },
    });

    const sel = document.getElementById("sensor-select");
    sel.innerHTML = data.sensor_meta.map(m => `<option value="${m.name}">${m.label} (${m.unit})</option>`).join("");
    const first = s.top_drivers.length ? s.top_drivers[0].sensor : data.sensor_meta[0].name;
    sel.value = first;
    sel.addEventListener("change", () => drawSensor(sel.value));
    drawSensor(first);

    document.querySelector("#drivers tbody").innerHTML = s.top_drivers.map(d => `
      <tr><td>${d.label}</td><td>${d.shift > 0 ? "+" : ""}${d.shift} ${d.unit}</td><td>${d.shift_sigma > 0 ? "+" : ""}${d.shift_sigma}σ</td></tr>`).join("");
  } catch (e) { showError(e.message); }
})();
