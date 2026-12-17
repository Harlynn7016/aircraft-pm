(async function () {
  try {
    const { metrics: m, economics: e } = await api("/api/metrics");
    const last = m.regression_last_cycle, c = m.classification;
    const pol = e.policies;

    setText("m-best", m.best_model);
    setText("m-rmse", fmt(last.rmse, 2));
    setText("m-r2", fmt(last.r2, 3));
    setText("m-auc", fmt(c.roc_auc, 3));
    setText("m-save", fmt(e.saving_vs_reactive_pct, 0));

    const names = Object.keys(m.test_all_cycles);
    drawChart("c-models", {
      type: "bar",
      data: { labels: names, datasets: [{ label: "Test RMSE", data: names.map(n => m.test_all_cycles[n].rmse),
               backgroundColor: names.map(n => n === m.best_model ? COLORS.blue : COLORS.grey), borderRadius: 6 }] },
      options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, title: { display: true, text: "RMSE (cycles)" } } } },
    });

    drawChart("c-scatter", {
      type: "scatter",
      data: { datasets: [
        { label: "Engines", data: m.scatter_last_cycle, backgroundColor: COLORS.blue, pointRadius: 4 },
        { label: "Perfect", type: "line", data: [{ x: 0, y: 0 }, { x: m.rul_cap, y: m.rul_cap }], borderColor: COLORS.red, borderDash: [6, 4], pointRadius: 0, borderWidth: 1.5 },
      ] },
      options: { scales: { x: { title: { display: true, text: "Actual RUL" }, min: 0, max: m.rul_cap }, y: { title: { display: true, text: "Predicted RUL" }, min: 0, max: m.rul_cap } } },
    });

    const imp = Object.entries(m.feature_importance).slice(0, 8);
    drawChart("c-importance", {
      type: "bar",
      data: { labels: imp.map(x => x[0]), datasets: [{ data: imp.map(x => +(100 * x[1]).toFixed(1)), backgroundColor: COLORS.teal, borderRadius: 5 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "% of importance" } } } },
    });

    const b = m.rmse_by_rul_bucket;
    drawChart("c-bucket", {
      type: "bar",
      data: { labels: Object.keys(b), datasets: [{ data: Object.values(b).map(v => +v.toFixed(2)), backgroundColor: COLORS.amber, borderRadius: 5 }] },
      options: { plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "True RUL (cycles)" } }, y: { beginAtZero: true, title: { display: true, text: "RMSE" } } } },
    });

    drawChart("c-roc", {
      type: "scatter",
      data: { datasets: [
        { label: `ROC (AUC ${c.roc_auc.toFixed(3)})`, showLine: true, pointRadius: 0, borderColor: COLORS.blue, borderWidth: 2.5,
          data: c.roc_curve.fpr.map((x, i) => ({ x, y: c.roc_curve.tpr[i] })) },
        { label: "Random guess", showLine: true, pointRadius: 0, borderColor: COLORS.grey, borderDash: [6, 4], borderWidth: 1.5,
          data: [{ x: 0, y: 0 }, { x: 1, y: 1 }] },
      ] },
      options: { scales: { x: { min: 0, max: 1, title: { display: true, text: "False positive rate" } }, y: { min: 0, max: 1, title: { display: true, text: "True positive rate" } } } },
    });

    const [[tn, fp], [fn, tp]] = c.confusion;
    setHTML("cm", `
      <tr><td></td><td class="lbl">Predicted healthy</td><td class="lbl">Predicted fails soon</td></tr>
      <tr><td class="lbl">Actually healthy</td><td style="background:#dcf5f1">${tn.toLocaleString()}</td><td style="background:#fff2d9">${fp.toLocaleString()}</td></tr>
      <tr><td class="lbl">Actually fails soon</td><td style="background:#fde8e9">${fn.toLocaleString()}</td><td style="background:#dcf5f1">${tp.toLocaleString()}</td></tr>`);
    document.getElementById("cm").className = "plain cm";
    setHTML("clf-metrics", `
      <div><dt>Precision</dt><dd>${pct(c.precision)}</dd></div><div><dt>Recall</dt><dd>${pct(c.recall)}</dd></div>
      <div><dt>F1</dt><dd>${fmt(c.f1, 3)}</dd></div><div><dt>Diagnosis acc.</dt><dd>${m.diagnosis_accuracy === null ? "–" : pct(m.diagnosis_accuracy)}</dd></div>`);

    setText("econ-note", `Simulated on ${e.n_engines} separate run-to-failure engines. Planned shop visit $${(e.cost_planned / 1000).toFixed(0)}k, in-service failure $${(e.cost_unplanned / 1000).toFixed(0)}k. Predictive policy pulls an engine when predicted RUL stays ≤ ${e.alert_rul} cycles for ${e.alert_persistence} cycles.`);
    const labels = ["Reactive", "Scheduled", "Predictive"], cols = [COLORS.red, COLORS.amber, COLORS.teal];
    const bar = (id, key, digits) => drawChart(id, {
      type: "bar",
      data: { labels, datasets: [{ data: pol.map(p => +p[key].toFixed(digits)), backgroundColor: cols, borderRadius: 6 }] },
      options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } },
    });
    bar("c-cost", "cost_per_1000_cycles_usd", 0); bar("c-life", "life_utilisation_pct", 1); bar("c-fail", "unplanned_failures", 0);
  } catch (err) { showError(err.message); }
})();
