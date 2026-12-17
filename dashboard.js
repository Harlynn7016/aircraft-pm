(async function () {
  let rows = [], filter = "all", query = "", sortKey = "predicted_rul", sortDir = 1;
  const order = { critical: 0, warning: 1, healthy: 2 };

  function renderTable() {
    const body = document.querySelector("#fleet-table tbody");
    let list = rows.filter(r => (filter === "all" || r.status === filter) && String(r.engine_id).includes(query.trim()));
    list.sort((a, b) => {
      const x = sortKey === "status" ? order[a.status] : a[sortKey];
      const y = sortKey === "status" ? order[b.status] : b[sortKey];
      return (x - y) * sortDir || a.engine_id - b.engine_id;
    });
    body.innerHTML = list.map(r => `
      <tr>
        <td><a href="/engine/${r.engine_id}"><strong>${r.engine_id}</strong></a></td>
        <td>${r.cycles}</td>
        <td>${fmt(r.predicted_rul)}</td>
        <td><span class="bar"><i style="width:${r.health_index}%;background:${healthColor(r.health_index)}"></i></span>${fmt(r.health_index, 0)}%</td>
        <td>${pct(r.failure_probability)}</td>
        <td>${badge(r.status)}</td>
        <td>${r.likely_component || "–"}</td>
      </tr>`).join("");
    document.getElementById("empty").hidden = list.length > 0;
  }

  try {
    const data = await api("/api/fleet");
    rows = data.engines;
    setText("k-total", data.total);
    setText("k-critical", data.counts.critical);
    setText("k-warning", data.counts.warning);
    setText("k-healthy", data.counts.healthy);
    setText("k-rul", fmt(data.avg_rul));

    drawChart("c-status", {
      type: "doughnut",
      data: { labels: ["Critical", "Warning", "Healthy"],
              datasets: [{ data: [data.counts.critical, data.counts.warning, data.counts.healthy],
                           backgroundColor: [COLORS.red, COLORS.amber, COLORS.teal], borderWidth: 2 }] },
      options: { cutout: "62%", plugins: { legend: { position: "right" } } },
    });

    const lowest = [...rows].sort((a, b) => a.predicted_rul - b.predicted_rul).slice(0, 12);
    drawChart("c-lowest", {
      type: "bar",
      data: { labels: lowest.map(r => "Eng " + r.engine_id),
              datasets: [{ label: "Predicted RUL (cycles)", data: lowest.map(r => r.predicted_rul),
                           backgroundColor: lowest.map(r => STATUS_COLOR[r.status]), borderRadius: 5 }] },
      options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, title: { display: true, text: "cycles" } } } },
    });
    renderTable();
  } catch (e) { showError(e.message); }

  document.getElementById("filters").addEventListener("click", ev => {
    const b = ev.target.closest(".chip"); if (!b) return;
    filter = b.dataset.f;
    document.querySelectorAll("#filters .chip").forEach(c => c.classList.toggle("active", c === b));
    renderTable();
  });
  document.getElementById("search").addEventListener("input", ev => { query = ev.target.value; renderTable(); });
  document.querySelectorAll("#fleet-table th[data-k]").forEach(th => th.addEventListener("click", () => {
    const k = th.dataset.k;
    sortDir = sortKey === k ? -sortDir : 1; sortKey = k; renderTable();
  }));
})();
