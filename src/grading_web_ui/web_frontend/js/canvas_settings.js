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

async function fetchCanvasKeyVerification() {
  const response = await fetch(`${API_BASE}/canvas/credentials/verify`, {credentials: 'include'});
  if (!response.ok) throw new Error('Could not check Canvas key');
  return response.json();
}

// Show whether the logged-in account's Canvas key works on the header button.
async function updateCanvasKeyBadge(result = null) {
  const button = document.getElementById('canvas-settings-btn');
  if (!button) return;
  try {
    result = result || await fetchCanvasKeyVerification();
  } catch {
    button.textContent = 'Canvas';
    button.title = 'Could not check Canvas key status';
    return;
  }
  const states = {
    ok: ['●', 'var(--success-color)', `Canvas key works (Canvas user: ${result.canvas_user?.name || 'unknown'})`],
    missing: ['●', 'var(--danger-color)', `No Canvas key saved for ${result.username}`],
    rejected: ['●', 'var(--danger-color)', 'Canvas rejected the saved key; it may have been rotated'],
  };
  const [dot, color, title] = result.ok ? states.ok
    : (states[result.problem] || ['●', 'var(--warning-color, #d97706)', result.message || 'Canvas key could not be checked']);
  button.innerHTML = `Canvas <span style="color:${color};" aria-hidden="true">${dot}</span>`;
  button.title = title;
  button.setAttribute('aria-label', `Canvas settings: ${title}`);
}

function renderCanvasKeyVerification(result) {
  const box = document.getElementById('canvas-key-verification');
  if (!box) return;
  if (result.ok) {
    const user = result.canvas_user || {};
    const who = [user.name, user.login_id && `(${user.login_id})`].filter(Boolean).join(' ');
    box.style.color = 'var(--success-color)';
    box.innerHTML = `Key works. Canvas sees it as <strong>${escapeCanvasText(who || 'an unnamed user')}</strong>.`;
  } else {
    box.style.color = 'var(--danger-color)';
    box.textContent = result.message || 'The Canvas key could not be verified.';
  }
}

async function checkCanvasKeyNow() {
  const box = document.getElementById('canvas-key-verification');
  if (box) {
    box.style.color = 'var(--gray-700)';
    box.textContent = 'Checking key with Canvas…';
  }
  try {
    const result = await fetchCanvasKeyVerification();
    renderCanvasKeyVerification(result);
    updateCanvasKeyBadge(result);
  } catch (err) {
    if (box) {
      box.style.color = 'var(--danger-color)';
      box.textContent = err.message;
    }
  }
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
      const detail = status.configured
        ? `Configured${status.updated_at ? ` · last updated ${new Date(status.updated_at).toLocaleString()}` : ''}`
        : 'Not configured';
      return `
        <form data-canvas-environment="${environment}" style="background:white; border:1px solid var(--gray-300); border-radius:8px; padding:18px; margin-bottom:14px;">
          <h3 style="margin:0 0 6px;">Canvas API key</h3>
          <p>Grader account: <strong>${escapeCanvasText(currentUser?.username || 'unknown')}</strong> · keys are saved per account</p>
          <p>Canvas URL: <span id="canvas-settings-url"></span></p>
          <p style="margin:0 0 6px; color:${status.configured ? 'var(--gray-700)' : 'var(--danger-color)'};">${detail}</p>
          ${status.configured ? '<p id="canvas-key-verification" style="margin:0 0 12px;"></p>' : ''}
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
    if (credentials.production?.configured) {
      checkCanvasKeyNow();
    } else {
      updateCanvasKeyBadge();
    }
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
    await loadCanvasCredentialSettings();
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
  } catch (err) {
    error.textContent = err.message;
    error.style.display = 'block';
  }
}
