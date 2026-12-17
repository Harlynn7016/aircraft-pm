/* Shared helpers for all pages. */
const COLORS = { blue: "#2f6fed", teal: "#12a594", amber: "#f5a524", red: "#e5484d", grey: "#8b97a8", navy: "#0f2238" };
const STATUS_COLOR = { critical: COLORS.red, warning: COLORS.amber, healthy: COLORS.teal };

if (window.Chart) {
  Chart.defaults.font.family = '-apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
  Chart.defaults.color = "#4a5b70";
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
}

const charts = {};
function drawChart(id, config) {
  if (charts[id]) charts[id].destroy();
  const el = document.getElementById(id);
  if (!el) return null;
  charts[id] = new Chart(el, config);
  return charts[id];
}

function showError(msg) {
  const el = document.getElementById("alert");
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
}
function clearError() { const el = document.getElementById("alert"); if (el) el.hidden = true; }

async function api(path, options) {
  let res;
  try { res = await fetch(path, options); }
  catch (e) { throw new Error("Cannot reach the server. Is it still running?"); }
  let data = null;
  try { data = await res.json(); } catch (e) { /* non-JSON error body */ }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
  return data;
}
function postJSON(path, body) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

function badge(status) { return `<span class="badge ${status}">${status}</span>`; }
function fmt(n, d = 1) { return n === null || n === undefined ? "–" : Number(n).toFixed(d); }
function pct(p, d = 1) { return p === null || p === undefined ? "–" : (100 * p).toFixed(d) + "%"; }
function setText(id, text) { const el = document.getElementById(id); if (el) el.textContent = text; }
function setHTML(id, html) { const el = document.getElementById(id); if (el) el.innerHTML = html; }
function healthColor(h) { return h < 24 ? COLORS.red : h < 48 ? COLORS.amber : COLORS.teal; }
