let aiModelSettings = null;

document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('cancel-ai-settings')?.addEventListener('click', () =>
    navigateToSection('session-section'));
  document.getElementById('save-my-ai-settings')?.addEventListener('click', () =>
    saveAIModelSettings('me'));
  document.getElementById('save-system-ai-settings')?.addEventListener('click', () =>
    saveAIModelSettings('system'));
});

function escapeAI(value) {
  const element = document.createElement('div');
  element.textContent = value || '';
  return element.innerHTML;
}

async function loadAIModelSettings() {
  const error = document.getElementById('ai-settings-error');
  error.style.display = 'none';
  try {
    const [settingsResponse, modelsResponse] = await Promise.all([
      fetch(`${API_BASE}/ai-settings`, {credentials: 'include'}),
      fetch(`${API_BASE}/ai-settings/models`, {credentials: 'include'}),
    ]);
    if (!settingsResponse.ok) {
      throw new Error((await settingsResponse.json()).detail || 'Could not load settings');
    }
    aiModelSettings = await settingsResponse.json();
    if (!modelsResponse.ok) {
      throw new Error((await modelsResponse.json()).detail || 'Could not load Bifrost models');
    }
    const models = (await modelsResponse.json()).models;
    const selected = aiModelSettings.default_model.model_id || '';
    if (selected && !models.some(model => model.id === selected)) {
      models.unshift({id: selected, display_name: `${selected} (currently selected)`});
    }
    document.getElementById('ai-settings-form').innerHTML = `
      <label style="display:block;max-width:620px;">
        <strong>Default model</strong>
        <small style="display:block;color:var(--gray-700);margin:4px 0 8px">
          Used for handwriting transcription and scanning. Current source: ${escapeAI(aiModelSettings.default_model.source)}.
        </small>
        <select id="default-ai-model" style="width:100%;padding:8px;box-sizing:border-box;">
          <option value="">Use system default</option>
          ${models.map(model => `<option value="${escapeAI(model.id)}"${model.id === selected ? ' selected' : ''}>${escapeAI(model.display_name)}</option>`).join('')}
        </select>
      </label>`;
  } catch (err) {
    error.textContent = err.message;
    error.style.display = 'block';
  }
}

function formatLatency(ms) {
  if (ms == null) return '—';
  return `${(ms / 1000).toFixed(ms >= 10000 ? 1 : 2)}s`;
}

async function loadHandwritingLatency() {
  const panel = document.getElementById('handwriting-latency-panel');
  if (!panel || currentUser?.role !== 'instructor') return;
  const heading = '<h3 style="margin-top:0">Handwriting transcription latency</h3>';
  panel.innerHTML = `${heading}<small>Loading…</small>`;
  let rows;
  try {
    const response = await fetch(`${API_BASE}/ai-settings/latency/handwriting`, {credentials: 'include'});
    if (!response.ok) throw new Error();
    rows = (await response.json()).rows;
  } catch {
    panel.innerHTML = `${heading}<small>Metrics unavailable.</small>`;
    return;
  }
  if (!rows.length) {
    panel.innerHTML = `${heading}<small>Metrics will appear after transcription requests finish.</small>`;
    return;
  }
  const cell = 'padding:6px 8px;text-align:right';
  panel.innerHTML = `${heading}
    <small style="display:block;margin-bottom:8px;color:var(--gray-700)">All-time latency of successful requests, per model.</small>
    <table style="width:100%;font-size:13px;border-collapse:collapse">
      <thead><tr>
        <th style="text-align:left;padding:6px 8px">Model</th>
        <th style="${cell}">Requests</th><th style="${cell}">Failed</th>
        <th style="${cell}">p50</th><th style="${cell}">p90</th>
      </tr></thead>
      <tbody>${rows.map(row => `<tr style="border-top:1px solid var(--gray-200)">
        <td style="padding:6px 8px;word-break:break-word">${escapeAI(row.model_id)}</td>
        <td style="${cell}">${row.samples}</td>
        <td style="${cell}${row.failures ? ';color:var(--danger-color)' : ''}">${row.failures}</td>
        <td style="${cell}">${formatLatency(row.p50_ms)}</td>
        <td style="${cell}">${formatLatency(row.p90_ms)}</td>
      </tr>`).join('')}</tbody>
    </table>`;
}

async function saveAIModelSettings(scope) {
  const model_id = document.getElementById('default-ai-model').value;
  if (scope === 'system' && !model_id) {
    alert('Choose a system default model.');
    return;
  }
  const response = await fetch(`${API_BASE}/ai-settings/${scope}`, {
    method: 'PUT', credentials: 'include', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({model_id})
  });
  if (!response.ok) {
    const error = await response.json();
    alert(error.detail || 'Could not save default model');
    return;
  }
  if (typeof transcriptionModelOptions !== 'undefined') transcriptionModelOptions = null;
  if (typeof transcriptionCache !== 'undefined') {
    Object.values(transcriptionCache).forEach(cache => delete cache.default);
  }
  await loadAIModelSettings();
}
