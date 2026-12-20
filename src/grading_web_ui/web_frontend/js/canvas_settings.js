// Per-user Canvas API credential settings.
document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('canvas-settings-back')?.addEventListener('click', () =>
    navigateToSection('session-section'));
});

function escapeCanvasText(value) {
  return String(value ?? '').replace(/[&<>'"]/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;',
  })[c]);
}

// Server timestamps are UTC without a zone marker.
function formatCanvasTimestamp(value) {
  if (!value) return '';
  const date = new Date(String(value).replace(' ', 'T') + (String(value).endsWith('Z') ? '' : 'Z'));
  return isNaN(date) ? String(value) : date.toLocaleString();
}

// Describe the cached key status. Reads only what the server stored; the key
// is checked against Canvas only when saved or when "Check key" is clicked.
function describeCanvasKeyStatus(status) {
  if (!status?.configured) {
    return {color: 'var(--danger-color)', text: 'No Canvas key saved for this account'};
  }
  if (status.verify_status === 'rejected') {
    return {
      color: 'var(--danger-color)',
      text: 'Canvas rejected this key' + (status.verified_at ? ` (${formatCanvasTimestamp(status.verified_at)})` : '') +
        '. It may have expired or been rotated.',
    };
  }
  if (status.verify_status === 'ok') {
    return {color: 'var(--success-color)', text: `Key worked when last checked (${formatCanvasTimestamp(status.verified_at)})`};
  }
  return {color: 'var(--warning-color, #d97706)', text: 'Key saved but not yet checked with Canvas'};
}

// Header indicator for the logged-in account's key, from the database only.
async function updateCanvasKeyBadge(credentials = null) {
  const button = document.getElementById('canvas-settings-btn');
  if (!button) return;
  try {
    if (!credentials) {
      const response = await fetch(`${API_BASE}/canvas/credentials`, {credentials: 'include'});
      if (!response.ok) return;
      credentials = (await response.json()).credentials;
    }
  } catch {
    return;
  }
  const {color, text} = describeCanvasKeyStatus(credentials.production);
  button.innerHTML = `Canvas <span style="color:${color};" aria-hidden="true">●</span>`;
  button.title = `${currentUser?.username || 'This account'}: ${text}`;
  button.setAttribute('aria-label', `Canvas settings. ${button.title}`);
}

async function checkCanvasKeyNow() {
  const box = document.getElementById('canvas-key-status');
  const error = document.getElementById('canvas-settings-error');
  if (box) {
    box.style.color = 'var(--gray-700)';
    box.textContent = 'Checking key with Canvas…';
  }
  error.style.display = 'none';
  try {
    const response = await fetch(`${API_BASE}/canvas/credentials/verify`, {method: 'POST', credentials: 'include'});
    if (!response.ok) throw new Error('Could not check Canvas key');
    const result = await response.json();
    renderCanvasKeyCheckResult(result, result.credentials);
  } catch (err) {
    error.textContent = err.message;
    error.style.display = 'block';
  }
}

function renderCanvasKeyCheckResult(result, credentials) {
  const box = document.getElementById('canvas-key-status');
  updateCanvasKeyBadge(credentials);
  if (!box) return;
  // Outages leave the cached status alone, so report them separately.
  if (result && !result.ok && !['missing', 'rejected'].includes(result.problem)) {
    box.style.color = 'var(--warning-color, #d97706)';
    box.textContent = result.message || 'Could not check the key with Canvas.';
    return;
  }
  const {color, text} = describeCanvasKeyStatus(credentials.production);
  box.style.color = color;
  box.textContent = text;
}

function canvasEnvironmentLabel(environment) {
  return environment === 'production' ? 'Production' : 'Development / Beta';
}

async function loadCanvasCredentialSettings() {
  const form = document.getElementById('canvas-settings-form');
  const error = document.getElementById('canvas-settings-error');
  if (!form || !error) return;
  error.style.display = 'none';
  form.textContent = 'Loading Canvas key status…';
  try {
    const response = await fetch(`${API_BASE}/canvas/credentials`, {credentials: 'include'});
    if (!response.ok) throw new Error((await response.json()).detail || 'Could not load Canvas key status');
    const {credentials, canvas_url} = await response.json();
    form.innerHTML = ['production'].map((environment) => {
      const status = credentials[environment];
      const {color, text} = describeCanvasKeyStatus(status);
      const saved = status.configured && status.updated_at
        ? `<p style="margin:0 0 6px; color:var(--gray-700);">Saved ${escapeCanvasText(formatCanvasTimestamp(status.updated_at))}</p>`
        : '';
      return `
        <form data-canvas-environment="${environment}" style="background:white; border:1px solid var(--gray-300); border-radius:8px; padding:18px; margin-bottom:14px;">
          <h3 style="margin:0 0 6px;">Canvas API key</h3>
          <p>Grader account: <strong>${escapeCanvasText(currentUser?.username || 'unknown')}</strong> · keys are saved per account</p>
          <p>Canvas URL: <span id="canvas-settings-url"></span></p>
          ${saved}
          <p id="canvas-key-status" style="margin:0 0 12px; color:${color};">${escapeCanvasText(text)}</p>
          <label style="display:block; margin-bottom:8px;">Canvas API key
            <textarea name="api_key" rows="2" autocomplete="off" autocapitalize="none" spellcheck="false" data-lpignore="true" data-1p-ignore="true" placeholder="Paste a new key to save or replace it" style="display:block; width:100%; margin-top:4px; box-sizing:border-box; resize:vertical; font-family:monospace;" aria-label="Canvas API key"></textarea>
          </label>
          <div style="display:flex; gap:8px;">
            <button type="submit" class="btn btn-primary">Save key</button>
            ${status.configured ? '<button type="button" class="btn btn-secondary" data-check-canvas-key>Check key</button>' : ''}
            ${status.configured ? '<button type="button" class="btn btn-danger" data-remove-canvas-key>Remove key</button>' : ''}
          </div>
        </form>`;
    }).join('');
    document.getElementById('canvas-settings-url').textContent = canvas_url;
    form.querySelectorAll('form[data-canvas-environment]').forEach((keyForm) => {
      keyForm.addEventListener('submit', saveCanvasCredential);
      keyForm.querySelector('[data-remove-canvas-key]')?.addEventListener('click', removeCanvasCredential);
      keyForm.querySelector('[data-check-canvas-key]')?.addEventListener('click', checkCanvasKeyNow);
    });
    updateCanvasKeyBadge(credentials);
  } catch (err) {
    error.textContent = err.message;
    error.style.display = 'block';
    form.textContent = '';
  }
}

async function saveCanvasCredential(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const apiKey = form.elements.api_key.value.trim();
  if (!apiKey) return;
  const error = document.getElementById('canvas-settings-error');
  error.style.display = 'none';
  try {
    const response = await fetch(`${API_BASE}/canvas/credentials`, {
      method: 'PUT', headers: {'Content-Type': 'application/json'}, credentials: 'include',
      body: JSON.stringify({environment: form.dataset.canvasEnvironment, api_key: apiKey}),
    });
    if (!response.ok) throw new Error((await response.json()).detail || 'Could not save Canvas API key');
    const {credentials, verification} = await response.json();
    await loadCanvasCredentialSettings();
    renderCanvasKeyCheckResult(verification, credentials);
  } catch (err) {
    error.textContent = err.message;
    error.style.display = 'block';
  }
}

async function removeCanvasCredential(event) {
  const form = event.currentTarget.closest('form');
  if (!confirm('Remove your Canvas API key?')) return;
  const error = document.getElementById('canvas-settings-error');
  error.style.display = 'none';
  try {
    const response = await fetch(`${API_BASE}/canvas/credentials/${form.dataset.canvasEnvironment}`, {
      method: 'DELETE', credentials: 'include',
    });
    if (!response.ok) throw new Error((await response.json()).detail || 'Could not remove Canvas API key');
    await loadCanvasCredentialSettings();
    updateCanvasKeyBadge();
  } catch (err) {
    error.textContent = err.message;
    error.style.display = 'block';
  }
}
