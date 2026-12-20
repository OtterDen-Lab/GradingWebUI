// Main application logic

const API_BASE = '/api';
let currentSession = null;
let sessionsCache = [];
let cloneSessionSource = null;
let compareSessionSelections = new Set();
let currentUser = null;
let mockRosterEnabled = false;
let sessionNameDirty = false;

// The address bar is the durable part of the UI state.  Session data itself
// remains in the API/database; these helpers only describe which view to
// restore after a refresh or a browser Back/Forward action.
function getRouteFromLocation() {
    const match = window.location.pathname.match(/^\/(\d+)(?:\/(\d+))?\/?$/);
    if (!match) return null;

    const sessionId = Number(match[1]);
    const problemNumber = match[2] === undefined ? null : Number(match[2]);
    if (!Number.isSafeInteger(sessionId) || sessionId <= 0 ||
        (problemNumber !== null && (!Number.isSafeInteger(problemNumber) || problemNumber <= 0))) {
        return null;
    }
    return { sessionId, problemNumber };
}

function setApplicationPath(path, { replace = false } = {}) {
    if (window.location.pathname === path) return;
    const method = replace ? 'replaceState' : 'pushState';
    window.history[method]({}, '', path);
}

function updateRouteForSession() {
    if (currentSession?.id) {
        setApplicationPath(`/${currentSession.id}`);
    }
}

function updateRouteForProblem() {
    if (!currentSession?.id || !currentProblemNumber) return;
    setApplicationPath(`/${currentSession.id}/${currentProblemNumber}`);
}

async function restoreRouteFromLocation() {
    const route = getRouteFromLocation();
    if (!route) {
        currentSession = null;
        navigateToSection('session-section');
        await loadSessions();
        return;
    }

    try {
        await selectSession(route.sessionId, {
            updateRoute: false,
            destination: route.problemNumber === null ? 'stats' : 'problem',
            problemNumber: route.problemNumber
        });
    } catch (error) {
        console.error('Failed to restore route:', error);
        alert('This grading session is unavailable or you do not have access to it.');
        setApplicationPath('/', { replace: true });
        currentSession = null;
        navigateToSection('session-section');
        await loadSessions();
    }
}

// Helper function to recursively get all files from dropped items (including directories)
async function getAllFilesFromDataTransfer(dataTransferItems) {
    const files = [];

    // Process each dropped item
    for (const item of dataTransferItems) {
        const entry = item.webkitGetAsEntry ? item.webkitGetAsEntry() : null;

        if (entry) {
            if (entry.isFile) {
                const file = await new Promise((resolve) => entry.file(resolve));
                files.push(file);
            } else if (entry.isDirectory) {
                const dirFiles = await readDirectory(entry);
                files.push(...dirFiles);
            }
        } else {
            // Fallback for browsers that don't support webkitGetAsEntry
            const file = item.getAsFile();
            if (file) files.push(file);
        }
    }

    return files;
}

// Recursively read all files in a directory
async function readDirectory(directoryEntry) {
    const files = [];
    const reader = directoryEntry.createReader();

    // readEntries must be called repeatedly until it returns empty array
    const readEntries = async () => {
        return new Promise((resolve, reject) => {
            reader.readEntries(resolve, reject);
        });
    };

    let entries;
    do {
        entries = await readEntries();
        for (const entry of entries) {
            if (entry.isFile) {
                const file = await new Promise((resolve) => entry.file(resolve));
                files.push(file);
            } else if (entry.isDirectory) {
                const subFiles = await readDirectory(entry);
                files.push(...subFiles);
            }
        }
    } while (entries.length > 0);

    return files;
}

// Check authentication status
async function checkAuth() {
    try {
        const response = await fetch(`${API_BASE}/auth/me`, {
            credentials: 'include'
        });

        if (response.ok) {
            currentUser = await response.json();
            console.log('Authenticated as:', currentUser.username, `(${currentUser.role})`);

            // Update UI with user info
            updateUserDisplay();

            // Hide instructor-only features for TAs
            if (currentUser.role === 'ta') {
                hideInstructorUI();
            }
        } else {
            // Not authenticated - redirect to login
            window.location.href = '/login.html';
        }
    } catch (error) {
        console.error('Auth check failed:', error);
        // On error, redirect to login
        window.location.href = '/login.html';
    }
}

// Update user display in header
function updateUserDisplay() {
    const userDisplay = document.getElementById('user-display');
    if (userDisplay && currentUser) {
        const roleLabel = currentUser.role === 'instructor' ? 'Instructor' : 'TA';
        userDisplay.innerHTML = `
            <span style="margin-right: 10px;">
                Logged in as <strong>${currentUser.username}</strong> (${roleLabel})
            </span>
            <button id="change-password-btn" class="btn btn-secondary" style="margin-right: 5px;">Change Password</button>
            <button id="canvas-settings-btn" class="btn btn-secondary" style="margin-right: 5px;">Canvas</button>
            <button id="ai-settings-btn" class="btn btn-secondary" style="margin-right: 5px;">Settings</button>
            <button id="logout-btn" class="btn btn-secondary">Logout</button>
        `;

        // Add logout handler
        document.getElementById('logout-btn').onclick = handleLogout;

        // Add change password handler
        document.getElementById('change-password-btn').onclick = openChangePasswordModal;
        document.getElementById('canvas-settings-btn').onclick = () => {
            navigateToSection('canvas-settings-section');
            loadCanvasCredentialSettings();
        };
        document.getElementById('ai-settings-btn').onclick = () => {
            navigateToSection('ai-settings-section');
            loadAIModelSettings();
        };
        if (currentUser.role === 'instructor' && typeof updateCanvasKeyBadge === 'function') {
            updateCanvasKeyBadge();
        }
    }
}

// Handle logout
async function handleLogout() {
    try {
        await fetch(`${API_BASE}/auth/logout`, {
            method: 'POST',
            credentials: 'include'
        });
    } catch (error) {
        console.error('Logout error:', error);
    }

    // Always redirect to login, even if logout request failed
    window.location.href = '/login.html';
}

// Open change password modal
function openChangePasswordModal() {
    const modal = document.getElementById('change-password-modal');
    const form = document.getElementById('change-password-form');
    const errorDiv = document.getElementById('change-password-error');

    // Reset form and error message
    form.reset();
    errorDiv.style.display = 'none';

    // Show modal
    modal.style.display = 'flex';
}

// Close change password modal
function closeChangePasswordModal() {
    document.getElementById('change-password-modal').style.display = 'none';
}

// Handle password change form submission
async function handleChangePasswordSubmit(e) {
    e.preventDefault();

    const currentPassword = document.getElementById('current-password').value;
    const newPassword = document.getElementById('new-password').value;
    const confirmPassword = document.getElementById('confirm-new-password').value;
    const errorDiv = document.getElementById('change-password-error');
    const form = document.getElementById('change-password-form');

    // Clear previous errors
    errorDiv.style.display = 'none';

    // Validate passwords match
    if (newPassword !== confirmPassword) {
        errorDiv.textContent = 'New passwords do not match';
        errorDiv.style.display = 'block';
        return;
    }

    // Validate password length
    if (newPassword.length < 8) {
        errorDiv.textContent = 'New password must be at least 8 characters';
        errorDiv.style.display = 'block';
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/auth/change-password`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            credentials: 'include',
            body: JSON.stringify({
                current_password: currentPassword,
                new_password: newPassword
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to change password');
        }

        const result = await response.json();

        // Success - close modal and show success message
        closeChangePasswordModal();
        alert('Password changed successfully!');

    } catch (error) {
        console.error('Password change error:', error);
        errorDiv.textContent = error.message;
        errorDiv.style.display = 'block';
    }
}

// Hide instructor-only UI elements for TAs
function hideInstructorUI() {
    document.body.classList.add('role-ta');
}

// Initialize app
document.addEventListener('DOMContentLoaded', async () => {
  await checkAuth();
  await loadVersionTag();
  await loadMockRosterConfig();
  setupEventListeners();
  await restoreRouteFromLocation();
});

async function loadVersionTag() {
  const tagEl = document.getElementById('version-tag');
  if (!tagEl) return;

  try {
    const response = await fetch(`${API_BASE}/version`);
    if (!response.ok) {
      tagEl.style.display = 'none';
      return;
    }
    const data = await response.json();
    tagEl.textContent = data.display || data.tag || data.version || '';
    const isTesting = data.is_testing === true;
    tagEl.style.color = isTesting ? '#991b1b' : 'var(--gray-700)';
    tagEl.style.background = isTesting ? '#fef2f2' : '#eef2ff';
    tagEl.style.borderColor = isTesting ? '#fecaca' : '#c7d2fe';
    if (!tagEl.textContent) {
      tagEl.style.display = 'none';
    }
  } catch (error) {
    tagEl.style.display = 'none';
  }
}

async function loadMockRosterConfig() {
  const manualOption = document.getElementById('manual-source-option');
  if (!manualOption) return;

  try {
    const response = await fetch(`${API_BASE}/sessions/mock-roster-enabled`);
    const data = await response.json();
    mockRosterEnabled = !!data.enabled;
  } catch (error) {
    console.warn('Failed to load mock roster config:', error);
    mockRosterEnabled = false;
  }

  manualOption.style.display = mockRosterEnabled ? 'flex' : 'none';
}

function getSessionSource() {
  const selected = document.querySelector('input[name="session-source"]:checked');
  return selected ? selected.value : 'canvas';
}

function getNameHandling() {
  const selected = document.querySelector('input[name="name-handling"]:checked');
  return selected ? selected.value : 'ai';
}

function openNewSessionModal() {
  const modal = document.getElementById('new-session-modal');
  const form = document.getElementById('session-form');
  const sessionNameInput = document.getElementById('session-name-input');
  if (!modal || !form) return;

  form.reset();
  sessionNameDirty = false;
  const defaultSource = mockRosterEnabled ? 'manual' : 'canvas';
  document.querySelector(`input[name="session-source"][value="${defaultSource}"]`).checked = true;
  document.querySelector('input[name="name-handling"][value="ai"]').checked = true;
  const sessionQrScanEnabled = document.getElementById('session-qr-scan-enabled');
  const sessionQrScanMaxDpi = document.getElementById('session-qr-scan-max-dpi');
  const sessionLlmBlankDetection = document.getElementById('session-llm-blank-detection-enabled');
  if (sessionQrScanEnabled) {
    sessionQrScanEnabled.checked = false;
  }
  if (sessionQrScanMaxDpi) {
    sessionQrScanMaxDpi.value = '300';
  }
  if (sessionLlmBlankDetection) sessionLlmBlankDetection.checked = true;
  refreshSessionQrScanControls();
  applySessionSourceMode(defaultSource);
  if (defaultSource === 'manual') {
    maybeSuggestManualSessionName();
  }

  modal.style.display = 'flex';
}

function closeNewSessionModal() {
  const modal = document.getElementById('new-session-modal');
  if (!modal) return;
  modal.style.display = 'none';
  sessionNameDirty = false;
}

function getSessionQrScanSettings() {
    const enabledInput = document.getElementById('session-qr-scan-enabled');
    const maxDpiInput = document.getElementById('session-qr-scan-max-dpi');
    const enabled = enabledInput ? enabledInput.checked : false;
    const maxDpi = maxDpiInput ? parseInt(maxDpiInput.value, 10) : 300;
    return {
        enabled,
        maxDpi: Number.isInteger(maxDpi) ? maxDpi : 300
    };
}

function refreshSessionQrScanControls() {
    const enabledInput = document.getElementById('session-qr-scan-enabled');
    const maxDpiInput = document.getElementById('session-qr-scan-max-dpi');
    if (!enabledInput || !maxDpiInput) return;
    maxDpiInput.disabled = !enabledInput.checked;
}

function refreshUploadQrSettingsSummary() {
    const summaryEl = document.getElementById('upload-qr-settings-summary');
    if (!summaryEl) return;
    if (!currentSession) {
        summaryEl.textContent = '';
        return;
    }
    const enabled = currentSession.qr_scan_enabled === true;
    const maxDpi = Number.isInteger(currentSession.qr_scan_max_dpi)
        ? currentSession.qr_scan_max_dpi
        : 300;
    if (!enabled) {
        summaryEl.textContent = 'QR scanning is disabled for this session.';
        return;
    }
    summaryEl.textContent = `QR scanning is enabled for this session (max DPI: ${maxDpi}).`;
}

// Get status badge HTML with color coding
function getStatusBadge(status) {
    const statusConfig = {
        'preprocessing': { label: 'Processing', color: '#3b82f6' },  // blue
        'awaiting_alignment': { label: 'Awaiting Alignment', color: '#f97316' },  // orange
        'name_matching_needed': { label: 'Needs Matching', color: '#f59e0b' },  // amber
        'ready': { label: 'Ready to Grade', color: '#10b981' },  // green
        'grading': { label: 'Grading', color: '#8b5cf6' },  // purple
        'finalizing': { label: 'Finalizing', color: '#ec4899' },  // pink
        'finalized': { label: 'Finalized', color: '#6b7280' },  // grey
        'complete': { label: 'Complete', color: '#059669' },  // dark green (legacy)
        'error': { label: 'Error', color: '#ef4444' }  // red
    };

    const config = statusConfig[status] || { label: status, color: '#6b7280' };
    return `<span class="status-badge" style="background-color: ${config.color}; color: white; padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: 600;">${config.label}</span>`;
}

// Load existing sessions
async function loadSessions() {
    try {
        const response = await fetch(`${API_BASE}/sessions`);
        const sessions = await response.json();
        sessionsCache = sessions;

        const sessionList = document.getElementById('session-list');
        sessionList.innerHTML = '';

        sessions.forEach(session => {
            const item = document.createElement('div');
            item.className = 'session-item';

            // Get status badge HTML
            const statusBadge = getStatusBadge(session.status);
            const statusMessage = session.processing_message ? `<div class="session-status-message">${session.processing_message}</div>` : '';

            item.innerHTML = `
                <div class="session-item-content">
                    <div class="session-item-main">
                        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 5px;">
            <strong>${session.session_name || session.assignment_name}</strong>
                            ${statusBadge}
                        </div>
                        <div>${session.course_name || `Course ${session.course_id}`}</div>
                        ${statusMessage}
                    </div>
                    <div style="display: flex; gap: 8px;">
                        <button class="btn btn-secondary btn-small instructor-only" onclick="event.stopPropagation(); openCloneSessionModal(${session.id})">Clone</button>
                        <button class="btn btn-danger btn-small" onclick="event.stopPropagation(); deleteSession(${session.id})">Delete</button>
                    </div>
                </div>
            `;
            // The session list is a stable entry point: open the overview
            // rather than jumping straight into the next ungraded response.
            item.onclick = () => selectSession(session.id, { destination: 'stats' });
            sessionList.appendChild(item);
        });
    } catch (error) {
        console.error('Failed to load sessions:', error);
    }
}

function getNextCloneName(baseName) {
    const escaped = baseName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const regex = new RegExp(`^${escaped} - clone #(\\d+)$`, 'i');
    const used = new Set();
    sessionsCache.forEach(session => {
        const name = session.session_name || session.assignment_name || '';
        const match = name.match(regex);
        if (match) {
            used.add(parseInt(match[1], 10));
        }
    });
    let next = 1;
    while (used.has(next)) {
        next += 1;
    }
    return `${baseName} - clone #${next}`;
}

function openCloneSessionModal(sessionId) {
    const session = sessionsCache.find(s => s.id === sessionId);
    if (!session) return;

    cloneSessionSource = session;
    const modal = document.getElementById('clone-session-modal');
    const nameInput = document.getElementById('clone-session-name');
    const clearScores = document.getElementById('clone-clear-scores');
    const clearDefaultFeedback = document.getElementById('clone-clear-default-feedback');
    const clearAiNotes = document.getElementById('clone-clear-ai-notes');

    const baseName = session.session_name || session.assignment_name || `Session ${session.id}`;
    nameInput.value = getNextCloneName(baseName);
    clearScores.checked = true;
    clearDefaultFeedback.checked = false;
    clearAiNotes.checked = false;

    modal.style.display = 'flex';
    nameInput.focus();
}

document.getElementById('cancel-clone-session-btn').onclick = () => {
    document.getElementById('clone-session-modal').style.display = 'none';
    cloneSessionSource = null;
};

document.getElementById('clone-session-form').onsubmit = async (e) => {
    e.preventDefault();
    if (!cloneSessionSource) return;

    const nameInput = document.getElementById('clone-session-name');
    const payload = {
        new_name: nameInput.value.trim(),
        clear_scores: document.getElementById('clone-clear-scores').checked,
        clear_default_feedback: document.getElementById('clone-clear-default-feedback').checked,
        clear_ai_grading_notes: document.getElementById('clone-clear-ai-notes').checked
    };

    if (!payload.new_name) {
        alert('Please enter a name for the cloned session.');
        nameInput.focus();
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/sessions/${cloneSessionSource.id}/clone`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to clone session');
        }

        const newSession = await response.json();
        document.getElementById('clone-session-modal').style.display = 'none';
        cloneSessionSource = null;
        await loadSessions();
        await selectSession(newSession.id);
    } catch (error) {
        console.error('Failed to clone session:', error);
        alert(`Failed to clone session: ${error.message}`);
    }
};

function openCompareSessionsModal() {
    compareSessionSelections = new Set();
    renderCompareSessionsList();
    updateCompareSelectionCount();
    document.getElementById('compare-sessions-modal').style.display = 'flex';
}

function closeCompareSessionsModal() {
    document.getElementById('compare-sessions-modal').style.display = 'none';
    compareSessionSelections = new Set();
}

function renderCompareSessionsList() {
    const list = document.getElementById('compare-sessions-list');
    list.innerHTML = '';

    if (!sessionsCache.length) {
        list.innerHTML = '<div style="color: var(--gray-600);">No sessions available.</div>';
        return;
    }

    const sorted = [...sessionsCache].sort((a, b) => {
        const aName = a.session_name || a.assignment_name || `Session ${a.id}`;
        const bName = b.session_name || b.assignment_name || `Session ${b.id}`;
        return aName.localeCompare(bName);
    });

    sorted.forEach((session) => {
        const label = document.createElement('label');
        label.className = 'checkbox-list-row';
        label.style.padding = '6px 4px';

        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.value = session.id;
        checkbox.checked = compareSessionSelections.has(session.id);
        checkbox.addEventListener('change', (event) => {
            if (event.target.checked) {
                compareSessionSelections.add(session.id);
            } else {
                compareSessionSelections.delete(session.id);
            }
            updateCompareSelectionCount();
        });

        const name = session.session_name || session.assignment_name || `Session ${session.id}`;
        const courseId = session.course_id !== undefined && session.course_id !== null ? session.course_id : 'unknown';
        const course = session.course_name || `Course ${courseId}`;
        const meta = document.createElement('div');
        meta.className = 'checkbox-list-content';
        meta.innerHTML = `<strong>${name}</strong><div style="color: var(--gray-600); font-size: 12px;">${course} • ID ${session.id}</div>`;

        label.appendChild(checkbox);
        label.appendChild(meta);
        list.appendChild(label);
    });
}

function updateCompareSelectionCount() {
    const countEl = document.getElementById('compare-session-count');
    const selected = compareSessionSelections.size;
    if (selected === 0) {
        countEl.textContent = 'No sessions selected';
    } else {
        countEl.textContent = `${selected} session${selected === 1 ? '' : 's'} selected`;
    }
}

function getSelectedCompareSessionIds() {
    return Array.from(compareSessionSelections);
}

async function downloadCompareSessionsCsv(sessionIds) {
    const response = await fetch(`${API_BASE}/sessions/compare-export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_ids: sessionIds })
    });

    if (!response.ok) {
        let message = 'Failed to export comparison CSV';
        try {
            const error = await response.json();
            message = error.detail || message;
        } catch (err) {
            // Ignore JSON parsing failure.
        }
        throw new Error(message);
    }

    const blob = await response.blob();
    let filename = `session_comparison_${sessionIds.join('_')}.csv`;
    const disposition = response.headers.get('Content-Disposition');
    if (disposition) {
        const match = disposition.match(/filename=\"?([^\";]+)\"?/i);
        if (match) {
            filename = match[1];
        }
    }

    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
}

document.getElementById('compare-select-all-btn').onclick = () => {
    compareSessionSelections = new Set(sessionsCache.map(session => session.id));
    document.querySelectorAll('#compare-sessions-list input[type="checkbox"]').forEach((checkbox) => {
        checkbox.checked = true;
    });
    updateCompareSelectionCount();
};

document.getElementById('compare-clear-all-btn').onclick = () => {
    compareSessionSelections.clear();
    document.querySelectorAll('#compare-sessions-list input[type="checkbox"]').forEach((checkbox) => {
        checkbox.checked = false;
    });
    updateCompareSelectionCount();
};

document.getElementById('compare-sessions-cancel-btn').onclick = closeCompareSessionsModal;

document.getElementById('compare-sessions-modal').onclick = (event) => {
    if (event.target.id === 'compare-sessions-modal') {
        closeCompareSessionsModal();
    }
};

document.getElementById('compare-sessions-form').onsubmit = async (event) => {
    event.preventDefault();
    const sessionIds = getSelectedCompareSessionIds();
    if (sessionIds.length < 2) {
        alert('Select at least two sessions to compare.');
        return;
    }

    try {
        await downloadCompareSessionsCsv(sessionIds);
        closeCompareSessionsModal();
    } catch (error) {
        console.error('Failed to export comparison CSV:', error);
        alert(`Failed to export CSV: ${error.message}`);
    }
};

// Select a session
async function selectSession(sessionId, options = {}) {
    const {
        updateRoute = true,
        destination = null,
        problemNumber = null
    } = options;
    try {
        const response = await fetch(`${API_BASE}/sessions/${sessionId}`);
        if (!response.ok) {
            throw new Error(`Unable to load session (${response.status})`);
        }
        currentSession = await response.json();

        updateSessionInfo();
        if (updateRoute) {
            updateRouteForSession();
        }

        // A direct /<session> link deliberately opens statistics.  This is a
        // stable landing page even while a session is in another workflow
        // state.  A /<session>/<problem> link requests that problem instead.
        if (destination === 'stats') {
            navigateToSection('stats-section');
            return;
        }
        if (destination === 'problem') {
            window.__requestedProblemNumber = problemNumber;
            navigateToSection('grading-section');
            return;
        }

        if (currentSession.status === 'awaiting_alignment') {
            await prepareAlignment();
            return;
        }
        if (currentSession.status === 'preprocessing') {
            navigateToSection('upload-section');
            listenForStatusUpdates();
            document.getElementById('upload-status').textContent =
                currentSession.processing_message || 'Processing continues on the server...';
            return;
        }
        navigateToSection(getNextSectionForStatus(currentSession.status));
    } catch (error) {
        console.error('Failed to select session:', error);
        throw error;
    }
}

// Update session info in header
function updateSessionInfo() {
  const info = document.getElementById('session-info');
  const homeBtn = document.getElementById('home-btn');

  if (currentSession) {
        const mockTag = currentSession.mock_roster ? '<span style="margin-left: 10px; color: #b45309;">Mock roster</span>' : '';
        info.innerHTML = `
      ${currentSession.session_name || currentSession.assignment_name} - ${currentSession.course_name || `Course ${currentSession.course_id}`}
      <span style="margin-left: 20px;">Status: ${currentSession.status}</span>
      ${mockTag}
    `;
    homeBtn.style.display = 'block';  // Show home button when session is active
  } else {
    info.innerHTML = '';
    homeBtn.style.display = 'none';
  }
  refreshUploadQrSettingsSummary();
}

// Navigate to appropriate section based on status
function getNextSectionForStatus(status) {
    const sectionMap = {
        'preprocessing': 'upload-section',
        'awaiting_alignment': 'upload-section',
        'name_matching_needed': 'matching-section',
        'ready': 'grading-section',
        'grading': 'grading-section',
        'finalizing': 'stats-section',
        'finalized': 'stats-section',
        'complete': 'stats-section',
        'error': 'stats-section'
    };
    return sectionMap[status] || 'upload-section';
}

// Navigate between sections
function navigateToSection(sectionId) {
    document.querySelectorAll('.section').forEach(section => {
        section.classList.remove('active');
    });
    document.getElementById(sectionId).classList.add('active');
    if (sectionId === 'stats-section' && currentSession) {
        updateRouteForSession();
    }
}

// Setup event listeners
function setupEventListeners() {
  // Home button - go back to session selection
  document.getElementById('home-btn').onclick = () => {
    currentSession = null;
    document.getElementById('session-info').innerHTML = '';
    document.getElementById('home-btn').style.display = 'none';
    navigateToSection('session-section');
    setApplicationPath('/');
    loadSessions();
  };

  window.addEventListener('popstate', () => {
    restoreRouteFromLocation();
  });

  // New session button - open modal
  document.getElementById('new-session-btn').onclick = () => {
    openNewSessionModal();
  };
  document.getElementById('compare-sessions-btn').onclick = () => {
    openCompareSessionsModal();
  };

  // Canvas environment change handler
  document.getElementById('canvas-env-new').onchange = (e) => {
    if (getSessionSource() !== 'canvas') return;
    const useProd = e.target.value === 'true';
    loadCourses(useProd);
    // Clear assignment selection when environment changes
    document.getElementById('assignment-select').innerHTML = '<option value="">Select a course first</option>';
    document.getElementById('assignment-select').disabled = true;
    document.getElementById('assignment-info').textContent = '';
  };

  document.querySelectorAll('input[name="session-source"]').forEach((radio) => {
    radio.addEventListener('change', (e) => {
      applySessionSourceMode(e.target.value);
    });
  });

  document.getElementById('new-session-modal').onclick = (e) => {
    if (e.target.id === 'new-session-modal') {
      closeNewSessionModal();
    }
  };

  const sessionNameInput = document.getElementById('session-name-input');
  if (sessionNameInput) {
    sessionNameInput.addEventListener('input', () => {
      sessionNameDirty = true;
    });
  }

    // Import session button
    document.getElementById('import-session-btn').onclick = () => {
        document.getElementById('import-file-input').click();
    };

    document.getElementById('import-file-input').onchange = async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        try {
            // Create FormData and append file
            const formData = new FormData();
            formData.append('file', file);

            const response = await fetch(`${API_BASE}/sessions/import`, {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Import failed');
            }

            const result = await response.json();
            alert(`Successfully imported session: ${result.assignment_name}\n${result.submissions_imported} submissions imported`);

            // Reload sessions and select the new one
            await loadSessions();
            await selectSession(result.session_id);

        } catch (error) {
            console.error('Import failed:', error);
            alert(`Import failed: ${error.message}`);
        } finally {
            // Reset file input
            e.target.value = '';
        }
    };

    // Course selection handler
    document.getElementById('course-select').onchange = async (e) => {
        const courseId = e.target.value;
        const infoBox = document.getElementById('course-info');

        if (!courseId) {
            infoBox.textContent = '';
            infoBox.className = 'info-box';
            return;
        }

    const selectedOption = e.target.options[e.target.selectedIndex];
    const courseName = selectedOption.textContent;

        infoBox.textContent = `✓ Selected: ${courseName}`;
        infoBox.className = 'info-box success';

    // Load assignments for this course
    const useProd = document.getElementById('canvas-env-new').value === 'true';
    await loadAssignments(parseInt(courseId), useProd);

    maybeSuggestSessionName();
  };

    // Assignment selection handler
    document.getElementById('assignment-select').onchange = (e) => {
        const assignmentId = e.target.value;
        const infoBox = document.getElementById('assignment-info');

        if (!assignmentId) {
            infoBox.textContent = '';
            infoBox.className = 'info-box';
            return;
        }

        const selectedOption = e.target.options[e.target.selectedIndex];
        const assignmentName = selectedOption.textContent;
        const points = selectedOption.dataset.points;

        // Auto-populate points if available
        if (points && points !== 'null') {
            document.getElementById('canvas-points-input').value = points;
        }

    infoBox.textContent = `✓ Selected: ${assignmentName} (${points || '?'} points)`;
    infoBox.className = 'info-box success';

    maybeSuggestSessionName();
  };

    // Session form submission
    document.getElementById('session-form').onsubmit = createNewSession;

  // Cancel button
  document.getElementById('cancel-session-btn').onclick = () => {
    closeNewSessionModal();
  };

    // Upload area
    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('file-input');
    const sessionQrScanEnabledInput = document.getElementById('session-qr-scan-enabled');

    uploadArea.onclick = () => fileInput.click();
    if (sessionQrScanEnabledInput) {
        sessionQrScanEnabledInput.onchange = refreshSessionQrScanControls;
        refreshSessionQrScanControls();
    }

    uploadArea.ondragover = (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = 'var(--primary-color)';
    };

    uploadArea.ondragleave = () => {
        uploadArea.style.borderColor = 'var(--gray-200)';
    };

    uploadArea.ondrop = async (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = 'var(--gray-200)';

        // Handle both files and directories
        const items = e.dataTransfer.items;
        console.log('Drop event - number of items:', items ? items.length : 0);

        if (items) {
            console.log('Processing items...');
            const files = await getAllFilesFromDataTransfer(items);
            console.log('Total files extracted from drop:', files.length);
            console.log('File names:', files.map(f => f.name));

            // Filter to supported file types
            const supportedFiles = files.filter(file => {
                const name = file.name.toLowerCase();
                return !file.name.startsWith('.') && (
                    name.endsWith('.pdf') ||
                    name.endsWith('.zip') ||
                    name.endsWith('.yaml') ||
                    name.endsWith('.yml')
                );
            });
            console.log('Supported files after filtering:', supportedFiles.length);

            if (supportedFiles.length > 0) {
                // Create a new FileList-like object
                const dataTransfer = new DataTransfer();
                supportedFiles.forEach(file => dataTransfer.items.add(file));
                fileInput.files = dataTransfer.files;
                console.log('About to upload', fileInput.files.length, 'files');
                uploadFiles();
            } else {
                alert('No supported files found. Upload .pdf/.zip exam files and optionally one .yaml/.yml quiz file.');
            }
        } else {
            // Fallback for older browsers - still filter supported files
            const supportedFiles = Array.from(e.dataTransfer.files).filter(file => {
                const name = file.name.toLowerCase();
                return !file.name.startsWith('.') && (
                    name.endsWith('.pdf') ||
                    name.endsWith('.zip') ||
                    name.endsWith('.yaml') ||
                    name.endsWith('.yml')
                );
            });
            console.log('Fallback mode - supported files:', supportedFiles.length);
            if (supportedFiles.length > 0) {
                const dataTransfer = new DataTransfer();
                supportedFiles.forEach(file => dataTransfer.items.add(file));
                fileInput.files = dataTransfer.files;
                uploadFiles();
            } else {
                alert('No supported files found. Upload .pdf/.zip exam files and optionally one .yaml/.yml quiz file.');
            }
        }
    };

    fileInput.onchange = uploadFiles;

    // Upload more exams button from grading section
    document.getElementById('upload-more-btn').onclick = () => {
        if (!currentSession) return;

        // Reset upload area
        document.getElementById('upload-area').style.display = 'block';
        document.getElementById('upload-progress-container').style.display = 'none';
        document.getElementById('file-input').value = '';

        // Show helpful message
        const messageDiv = document.getElementById('initial-upload-message');
        messageDiv.style.display = 'block';
        messageDiv.innerHTML = '<strong>Adding more exams:</strong> Your existing split points and settings will be reused automatically.';

        navigateToSection('upload-section');
    };

    // Upload more exams button from stats section
    document.getElementById('upload-more-stats-btn').onclick = () => {
        if (!currentSession) return;

        // Reset upload area
        document.getElementById('upload-area').style.display = 'block';
        document.getElementById('upload-progress-container').style.display = 'none';
        document.getElementById('file-input').value = '';

        // Show helpful message
        const messageDiv = document.getElementById('initial-upload-message');
        messageDiv.style.display = 'block';
        messageDiv.innerHTML = '<strong>Adding more exams:</strong> Your existing split points and settings will be reused automatically.';

        navigateToSection('upload-section');
    };

    // Re-run blank detection button
    document.getElementById('rerun-blank-detection-btn').onclick = async () => {
        if (!currentSession) return;

        if (!confirm('Re-run blank detection on all problems in this session? This will update the blank detection results for all problems.')) {
            return;
        }

        const btn = document.getElementById('rerun-blank-detection-btn');
        const originalText = btn.textContent;
        btn.disabled = true;
        btn.textContent = '⏳ Starting...';

        try {
            const eventSource = new EventSource(`${API_BASE}/sessions/${currentSession.id}/rerun-blank-detection`);

            let totalProblems = 0;
            let currentProblem = 0;
            let blankCount = 0;
            let notBlankCount = 0;
            let errorCount = 0;

            eventSource.onmessage = (event) => {
                const data = JSON.parse(event.data);

                if (data.error) {
                    alert(`Error: ${data.error}`);
                    eventSource.close();
                    btn.disabled = false;
                    btn.textContent = originalText;
                    return;
                }

                switch (data.type) {
                    case 'start':
                        totalProblems = data.total;
                        btn.textContent = `⏳ Processing 0/${totalProblems}...`;
                        break;

                    case 'progress':
                        currentProblem = data.current;
                        if (data.is_blank) blankCount++;
                        else notBlankCount++;
                        btn.textContent = `⏳ Processing ${currentProblem}/${totalProblems} (${blankCount} blank, ${notBlankCount} not blank)`;
                        break;

                    case 'error':
                        errorCount++;
                        console.error(`Error on problem ${data.problem_number}: ${data.message}`);
                        break;

                    case 'complete':
                        eventSource.close();
                        btn.disabled = false;
                        btn.textContent = originalText;

                        alert(`Blank detection re-run complete!\n\n` +
                              `Total problems: ${data.total_problems}\n` +
                              `Blank detected: ${data.blank_detected}\n` +
                              `Not blank: ${data.not_blank}\n` +
                              `Errors: ${data.errors}`);

                        // Refresh stats display
                        showStatistics();
                        break;
                }
            };

            eventSource.onerror = (error) => {
                console.error('EventSource error:', error);
                eventSource.close();
                btn.disabled = false;
                btn.textContent = originalText;
                alert('Connection error during blank detection. Check console for details.');
            };

        } catch (error) {
            console.error('Error re-running blank detection:', error);
            alert('Failed to re-run blank detection. Check console for details.');
            btn.disabled = false;
            btn.textContent = originalText;
        }
    };

    // Re-scan QR codes button
    document.getElementById('rescan-qr-btn').onclick = async () => {
        if (!currentSession) return;

        if (!confirm(`Re-scan QR codes for all problems in this session?\n\nThis will:\n• Use progressive DPI (150→300→600→900) for optimal speed/quality\n• Extract QR codes from problem images\n• Update max_points from QR data\n• Enable "Show Answer" and explanation features\n\nThis may take several minutes for large sessions.`)) {
            return;
        }

        const btn = document.getElementById('rescan-qr-btn');
        const originalText = btn.textContent;
        btn.disabled = true;
        btn.textContent = '⏳ Scanning...';

        try {
            const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/rescan-qr`, {
                method: 'POST'
            });

            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Failed to rescan QR codes');
            }

            const result = await response.json();

            btn.disabled = false;
            btn.textContent = originalText;

            // Format DPI stats
            const dpiStats = result.dpi_stats || {};
            const dpiBreakdown = `DPI breakdown:\n` +
                `  150 DPI: ${dpiStats[150] || 0} QR codes\n` +
                `  300 DPI: ${dpiStats[300] || 0} QR codes\n` +
                `  600 DPI: ${dpiStats[600] || 0} QR codes\n` +
                `  900 DPI: ${dpiStats[900] || 0} QR codes`;

            alert(`QR code rescan complete!\n\n` +
                  `Submissions scanned: ${result.total_submissions}\n` +
                  `Problems scanned: ${result.total_problems_scanned}\n` +
                  `QR codes found: ${result.qr_codes_found}\n` +
                  `Problems updated: ${result.problems_updated}\n\n` +
                  dpiBreakdown);

            // Refresh stats display
            showStatistics();

        } catch (error) {
            console.error('Error rescanning QR codes:', error);
            alert(`Failed to rescan QR codes: ${error.message}`);
            btn.disabled = false;
            btn.textContent = originalText;
        }
    };

    // Password change modal event listeners
    document.getElementById('change-password-form').onsubmit = handleChangePasswordSubmit;
    document.getElementById('cancel-password-change').onclick = closeChangePasswordModal;

    // Close modal when clicking outside
    document.getElementById('change-password-modal').onclick = (e) => {
        if (e.target.id === 'change-password-modal') {
            closeChangePasswordModal();
        }
    };
}

// Load courses from Canvas
async function loadCourses(useProd = false) {
    const courseSelect = document.getElementById('course-select');
    const infoBox = document.getElementById('course-info');

    courseSelect.innerHTML = '<option value="">Loading courses...</option>';
    courseSelect.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/canvas/courses?use_prod=${useProd}`);
        if (!response.ok) {
            const error = await response.json().catch(() => ({}));
            throw new Error(typeof error.detail === 'string' ? error.detail : 'Failed to load courses');
        }

        const data = await response.json();

        courseSelect.innerHTML = '<option value="">-- Select a Course --</option>';
        data.courses.forEach(course => {
            const option = document.createElement('option');
            option.value = course.id;
            // Add star indicator for favorite courses
            const prefix = course.is_favorite ? '⭐ ' : '';
            option.textContent = prefix + course.name;
            courseSelect.appendChild(option);
        });

        courseSelect.disabled = false;
        infoBox.textContent = `Loaded ${data.courses.length} courses from ${data.canvas_url}`;
        infoBox.className = 'info-box success';

    } catch (error) {
        console.error('Failed to load courses:', error);
        courseSelect.innerHTML = '<option value="">Failed to load courses</option>';
        infoBox.textContent = error.message;
        infoBox.className = 'info-box error';
    }
}

// Load assignments for a course
async function loadAssignments(courseId, useProd = false) {
    const assignmentSelect = document.getElementById('assignment-select');
    const infoBox = document.getElementById('assignment-info');

    assignmentSelect.innerHTML = '<option value="">Loading assignments...</option>';
    assignmentSelect.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/canvas/courses/${courseId}/assignments?use_prod=${useProd}`);
        if (!response.ok) {
            throw new Error('Failed to load assignments');
        }

        const data = await response.json();

        assignmentSelect.innerHTML = '<option value="">-- Select an Assignment --</option>';
        data.assignments.forEach(assignment => {
            const option = document.createElement('option');
            option.value = assignment.id;
            option.textContent = assignment.name;
            option.dataset.points = assignment.points_possible;
            assignmentSelect.appendChild(option);
        });

        assignmentSelect.disabled = false;
        infoBox.textContent = `Loaded ${data.assignments.length} assignments`;
        infoBox.className = 'info-box success';

    } catch (error) {
        console.error('Failed to load assignments:', error);
        assignmentSelect.innerHTML = '<option value="">Failed to load assignments</option>';
        infoBox.textContent = 'Failed to load assignments';
        infoBox.className = 'info-box error';
    }
}

// Proxies can return empty or HTML errors. Preserve the HTTP status instead
// of masking the original failure with a JSON parsing exception.
async function readCreatedSession(response) {
  const context = `HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ''}`;
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`Session creation returned an empty or invalid response (${context}). Check the session list before retrying; the session may already have been created.`);
  }
  if (!response.ok) {
    const detail = typeof data?.detail === 'string' ? data.detail : 'The server rejected the request';
    throw new Error(`Failed to create session (${context}): ${detail}`);
  }
  if (!Number.isSafeInteger(data?.id) || data.id <= 0) {
    throw new Error(`Session creation returned incomplete data (${context}). Check the session list before retrying; the session may already have been created.`);
  }
  return data;
}

// Create new session
async function createNewSession(e) {
  e.preventDefault();
  const form = e.currentTarget;
  if (form?.dataset.submitting === 'true') return;

  const courseSelect = document.getElementById('course-select');
  const assignmentSelect = document.getElementById('assignment-select');
  const sessionNameInput = document.getElementById('session-name-input');
  const source = getSessionSource();
  const useMockRoster = source === 'manual';
  if (useMockRoster && !mockRosterEnabled) {
    alert('Manual setup is disabled. Enable ALLOW_MOCK_ROSTER to use mock sessions.');
    return;
  }

  let courseId = parseInt(courseSelect.value);
  let assignmentId = parseInt(assignmentSelect.value);
  let courseName = courseSelect.options[courseSelect.selectedIndex]?.textContent || '';
  let assignmentName = assignmentSelect.options[assignmentSelect.selectedIndex]?.textContent || '';
  let assignmentPoints = assignmentSelect.options[assignmentSelect.selectedIndex]?.dataset?.points;
  const sessionName = sessionNameInput.value.trim();

  if (useMockRoster) {
    courseId = 0;
    assignmentId = 0;
    courseName = 'Mock Course';
    assignmentName = sessionName || 'Mock Session';
    assignmentPoints = 100;
  }

  // Get points (either override or from assignment)
  const pointsInput = document.getElementById('canvas-points-input').value;
  const canvasPoints = pointsInput ? parseFloat(pointsInput) : (assignmentPoints ? parseFloat(assignmentPoints) : null);

  // Get environment setting
  const useProdCanvas = document.getElementById('canvas-env-new').value === 'true';
  const useAiNameExtraction = getNameHandling() === 'ai';
  const qrScanSettings = getSessionQrScanSettings();
  const llmBlankDetectionEnabled = document.getElementById('session-llm-blank-detection-enabled')?.checked !== false;

  const submitButton = form?.querySelector('button[type="submit"]');
  if (form) form.dataset.submitting = 'true';
  if (submitButton) submitButton.disabled = true;
  try {
    const response = await fetch(`${API_BASE}/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        course_id: courseId,
        assignment_id: assignmentId,
        assignment_name: assignmentName,
        course_name: courseName,
        session_name: sessionName || assignmentName,
        canvas_points: canvasPoints,
        use_prod_canvas: useProdCanvas,
        use_mock_roster: useMockRoster,
        use_ai_name_extraction: useAiNameExtraction,
        qr_scan_enabled: qrScanSettings.enabled,
        qr_scan_max_dpi: qrScanSettings.maxDpi,
        llm_blank_detection_enabled: llmBlankDetectionEnabled
      })
    });

    currentSession = await readCreatedSession(response);

    closeNewSessionModal();

    updateSessionInfo();
    navigateToSection('upload-section');
  } catch (error) {
    console.error('Failed to create session:', error);
    alert(error.message || 'Failed to create session');
  } finally {
    if (form) delete form.dataset.submitting;
    if (submitButton) submitButton.disabled = false;
  }
}

function applySessionSourceMode(mode) {
  if (mode === 'manual' && !mockRosterEnabled) {
    mode = 'canvas';
    const canvasRadio = document.querySelector('input[name="session-source"][value="canvas"]');
    if (canvasRadio) {
      canvasRadio.checked = true;
    }
  }
  const courseSelect = document.getElementById('course-select');
  const assignmentSelect = document.getElementById('assignment-select');
  const courseInfo = document.getElementById('course-info');
  const assignmentInfo = document.getElementById('assignment-info');
  const mockFields = document.getElementById('manual-session-fields');
  const canvasFields = document.getElementById('canvas-session-fields');
  const sessionNameInput = document.getElementById('session-name-input');
  const overrides = document.getElementById('canvas-overrides');

  const isManual = mode === 'manual';

  if (mockFields) {
    mockFields.style.display = isManual ? 'block' : 'none';
  }
  if (canvasFields) {
    canvasFields.style.display = isManual ? 'none' : 'block';
  }

  courseSelect.required = !isManual;
  assignmentSelect.required = !isManual;
  sessionNameInput.required = true;

  courseSelect.disabled = isManual;
  assignmentSelect.disabled = isManual;

  if (isManual) {
    courseSelect.innerHTML = '<option value="">Manual setup selected</option>';
    assignmentSelect.innerHTML = '<option value="">Manual setup selected</option>';
    courseInfo.textContent = '';
    assignmentInfo.textContent = '';
    if (overrides) {
      overrides.open = false;
    }
    maybeSuggestManualSessionName();
  } else {
    const useProd = document.getElementById('canvas-env-new').value === 'true';
    loadCourses(useProd);
  }
}

function maybeSuggestManualSessionName() {
  const sessionNameInput = document.getElementById('session-name-input');
  if (!sessionNameInput || sessionNameDirty || sessionNameInput.value.trim()) return;

  const now = new Date();
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, '0');
  const day = String(now.getDate()).padStart(2, '0');
  const hours = String(now.getHours()).padStart(2, '0');
  const minutes = String(now.getMinutes()).padStart(2, '0');
  const seconds = String(now.getSeconds()).padStart(2, '0');

  sessionNameInput.value = `${year}-${month}-${day} ${hours}:${minutes}:${seconds}`;
}

function maybeSuggestSessionName() {
  const sessionNameInput = document.getElementById('session-name-input');
  if (!sessionNameInput || sessionNameDirty) return;

  const courseSelect = document.getElementById('course-select');
  const assignmentSelect = document.getElementById('assignment-select');
  const courseName = courseSelect.options[courseSelect.selectedIndex]?.textContent || '';
  const assignmentName = assignmentSelect.options[assignmentSelect.selectedIndex]?.textContent || '';

  if (courseName && assignmentName && !assignmentName.startsWith('Select')) {
    sessionNameInput.value = `${courseName} - ${assignmentName}`;
  }
}

// Upload files
async function uploadFiles() {
    const fileInput = document.getElementById('file-input');
    if (!fileInput.files.length || !currentSession) return;

    const formData = new FormData();
    for (const file of fileInput.files) {
        formData.append('files', file);
    }

    try {
        // Upload the files
        const response = await fetch(`${API_BASE}/uploads/${currentSession.id}/upload`, {
            method: 'POST',
            body: formData
        });

        const result = await response.json();
        console.log('Upload response:', result);
        if (!response.ok) {
            throw new Error(result.detail || 'Upload failed');
        }

        // Refresh session status immediately (before processing/selection starts)
        const sessionResponse = await fetch(`${API_BASE}/sessions/${currentSession.id}`);
        if (sessionResponse.ok) {
            currentSession = await sessionResponse.json();
            updateSessionInfo();
        }

        if (result.status === 'awaiting_name_box') {
            if (uploadEventSource) {
                uploadEventSource.close();
                uploadEventSource = null;
            }
            await startNameBoxSelection();
            return;
        }

        if (result.status !== 'processing') {
            document.getElementById('upload-progress-container').style.display = 'block';
            document.getElementById('upload-status').textContent = result.message;
            return;
        }

        // Connect to SSE stream for processing updates
        listenForStatusUpdates();
        document.getElementById('upload-status').textContent = result.message;

    } catch (error) {
        console.error('Upload failed:', error);
        alert('Upload failed');
        // Close SSE connection on error
        if (uploadEventSource) {
            uploadEventSource.close();
            uploadEventSource = null;
        }
    }
}

let nameBoxSelectionState = null;
const NAME_BOX_SELECTION_CONTAINER_ID = 'name-box-selection-container';

function removeNameBoxSelectionContainer() {
    const existing = document.getElementById(NAME_BOX_SELECTION_CONTAINER_ID);
    if (existing) {
        existing.remove();
    }
}

async function startNameBoxSelection() {
    if (!currentSession) return;

    navigateToSection('upload-section');
    document.getElementById('upload-progress-container').style.display = 'block';
    document.getElementById('upload-status').textContent = 'Loading page preview for name-box selection...';

    const response = await fetch(`${API_BASE}/uploads/${currentSession.id}/name-box-preview`);
    const data = await response.json();
    if (!response.ok) {
        throw new Error(data.detail || 'Failed to load name-box preview');
    }

    showNameBoxSelectionInterface(data);
}

function getCanvasPoint(event, canvas) {
    const rect = canvas.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((event.clientY - rect.top) / rect.height) * canvas.height;
    return {
        x: Math.max(0, Math.min(canvas.width, x)),
        y: Math.max(0, Math.min(canvas.height, y))
    };
}

function rectFromPoints(a, b) {
    const x = Math.min(a.x, b.x);
    const y = Math.min(a.y, b.y);
    const width = Math.abs(a.x - b.x);
    const height = Math.abs(a.y - b.y);
    return { x, y, width, height };
}

function drawNameBoxSelection() {
    if (!nameBoxSelectionState) return;
    const { canvas, image, selectedRect, dragStart, dragCurrent } = nameBoxSelectionState;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0);

    let rect = selectedRect;
    if (dragStart && dragCurrent) {
        rect = rectFromPoints(dragStart, dragCurrent);
    }
    if (!rect || rect.width <= 0 || rect.height <= 0) {
        return;
    }

    ctx.save();
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#dc2626';
    ctx.fillStyle = 'rgba(220, 38, 38, 0.18)';
    ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);
    ctx.fillRect(rect.x, rect.y, rect.width, rect.height);
    ctx.restore();
}

function showNameBoxSelectionInterface(previewData) {
    const statusDiv = document.getElementById('upload-status');
    const container = document.getElementById('upload-progress-container');
    const progressBar = document.getElementById('upload-progress');
    const progressFill = document.getElementById('upload-progress-fill');
    const uploadArea = document.getElementById('upload-area');

    removeNameBoxSelectionContainer();
    uploadArea.style.display = 'none';
    progressBar.style.display = 'none';
    progressFill.style.width = '0%';
    progressFill.textContent = '';
    progressFill.innerHTML = '';

    statusDiv.innerHTML = `
        <h3>Select Name Box</h3>
        <p>Draw a box around the student-name area on this merged first-page preview (${previewData.pages_merged || 1} exams combined). This will be reused for all uploaded exams in this session.</p>
        <div style="display: flex; gap: 10px; margin-top: 10px;">
            <button id="submit-name-box-btn" class="btn btn-primary">Use This Box & Extract Names</button>
            <button id="reset-name-box-btn" class="btn btn-secondary">Reset Box</button>
            <button id="cancel-name-box-btn" class="btn btn-secondary">Cancel</button>
        </div>
    `;

    const previewWrapper = document.createElement('div');
    previewWrapper.id = NAME_BOX_SELECTION_CONTAINER_ID;
    previewWrapper.style.cssText = 'margin-top: 16px; display: flex; justify-content: center;';
    const previewFrame = document.createElement('div');
    previewFrame.style.cssText = 'background: white; border: 1px solid var(--gray-300); border-radius: 8px; padding: 12px; max-width: 95%;';

    const helpText = document.createElement('p');
    helpText.style.cssText = 'margin: 0 0 10px 0; color: var(--gray-700); font-size: 14px;';
    helpText.textContent = 'Click and drag to draw the name box. You can redraw it at any time before submitting.';

    const canvas = document.createElement('canvas');
    canvas.id = 'name-box-canvas';
    canvas.style.cssText = 'display: block; border: 1px solid var(--gray-200); max-width: 100%; height: auto; cursor: crosshair;';

    previewFrame.appendChild(helpText);
    previewFrame.appendChild(canvas);
    previewWrapper.appendChild(previewFrame);
    container.appendChild(previewWrapper);

    const img = new Image();
    img.onload = () => {
        canvas.width = img.width;
        canvas.height = img.height;
        const displayWidth = Math.min(img.width, ALIGNMENT_DEFAULT_DISPLAY_WIDTH);
        canvas.style.width = `${displayWidth}px`;

        nameBoxSelectionState = {
            canvas,
            image: img,
            selectedRect: null,
            dragStart: null,
            dragCurrent: null
        };

        const existing = previewData.existing_name_box;
        if (existing) {
            nameBoxSelectionState.selectedRect = {
                x: existing.x * canvas.width,
                y: existing.y * canvas.height,
                width: existing.width * canvas.width,
                height: existing.height * canvas.height
            };
        }
        drawNameBoxSelection();
    };
    img.onerror = () => {
        statusDiv.innerHTML = '<h3>Select Name Box</h3><p style="color: var(--danger-color);">Failed to load preview image. Please re-upload and try again.</p>';
    };
    img.src = `data:image/png;base64,${previewData.page_image}`;

    canvas.addEventListener('mousedown', (event) => {
        if (!nameBoxSelectionState) return;
        const point = getCanvasPoint(event, canvas);
        nameBoxSelectionState.dragStart = point;
        nameBoxSelectionState.dragCurrent = point;
        drawNameBoxSelection();
    });

    canvas.addEventListener('mousemove', (event) => {
        if (!nameBoxSelectionState || !nameBoxSelectionState.dragStart) return;
        nameBoxSelectionState.dragCurrent = getCanvasPoint(event, canvas);
        drawNameBoxSelection();
    });

    const finalizeDragSelection = (event) => {
        if (!nameBoxSelectionState || !nameBoxSelectionState.dragStart) return;
        nameBoxSelectionState.dragCurrent = getCanvasPoint(event, canvas);
        const rect = rectFromPoints(nameBoxSelectionState.dragStart, nameBoxSelectionState.dragCurrent);
        nameBoxSelectionState.dragStart = null;
        nameBoxSelectionState.dragCurrent = null;
        if (rect.width >= 8 && rect.height >= 8) {
            nameBoxSelectionState.selectedRect = rect;
        }
        drawNameBoxSelection();
    };

    canvas.addEventListener('mouseup', finalizeDragSelection);
    canvas.addEventListener('mouseleave', finalizeDragSelection);

    document.getElementById('reset-name-box-btn').onclick = () => {
        if (!nameBoxSelectionState) return;
        nameBoxSelectionState.selectedRect = null;
        nameBoxSelectionState.dragStart = null;
        nameBoxSelectionState.dragCurrent = null;
        drawNameBoxSelection();
    };

    document.getElementById('cancel-name-box-btn').onclick = () => {
        if (confirm('Cancel name-box selection? You will need to re-upload exams to continue.')) {
            removeNameBoxSelectionContainer();
            document.getElementById('upload-area').style.display = 'block';
            document.getElementById('upload-progress-container').style.display = 'none';
            document.getElementById('file-input').value = '';
            nameBoxSelectionState = null;
        }
    };

    document.getElementById('submit-name-box-btn').onclick = submitNameBoxSelection;
}

async function submitNameBoxSelection() {
    if (!currentSession || !nameBoxSelectionState || !nameBoxSelectionState.selectedRect) {
        alert('Please draw a name box before continuing.');
        return;
    }

    const submitBtn = document.getElementById('submit-name-box-btn');
    submitBtn.disabled = true;
    submitBtn.textContent = 'Saving...';

    try {
        const { canvas, selectedRect } = nameBoxSelectionState;
        const payload = {
            x: selectedRect.x / canvas.width,
            y: selectedRect.y / canvas.height,
            width: selectedRect.width / canvas.width,
            height: selectedRect.height / canvas.height
        };

        const response = await fetch(`${API_BASE}/uploads/${currentSession.id}/submit-name-box`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const result = await response.json();
        if (!response.ok) {
            throw new Error(result.detail || 'Failed to save name box');
        }

        removeNameBoxSelectionContainer();
        nameBoxSelectionState = null;
        document.getElementById('upload-progress').style.display = 'block';
        document.getElementById('upload-status').textContent = result.message || 'Extracting names...';
        listenForStatusUpdates();
    } catch (error) {
        console.error('Failed to submit name box:', error);
        alert(`Failed to submit name box: ${error.message}`);
        submitBtn.disabled = false;
        submitBtn.textContent = 'Use This Box & Extract Names';
    }
}

// Delete a session
async function deleteSession(sessionId) {
    if (!confirm('Are you sure you want to delete this session? This cannot be undone.')) {
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/sessions/${sessionId}`, {
            method: 'DELETE'
        });

        if (response.ok) {
            // Reload sessions list
            loadSessions();
        } else {
            alert('Failed to delete session');
        }
    } catch (error) {
        console.error('Failed to delete session:', error);
        alert('Failed to delete session');
    }
}

// Listen for status updates via SSE
let uploadEventSource = null;

function listenForStatusUpdates() {
    const container = document.getElementById('upload-progress-container');
    const progressBar = document.getElementById('upload-progress');
    const progressFill = document.getElementById('upload-progress-fill');
    const statusDiv = document.getElementById('upload-status');

    removeNameBoxSelectionContainer();

    // Show progress container
    container.style.display = 'block';
    progressBar.style.display = 'block';
    statusDiv.textContent = 'Starting upload processing...';
    progressFill.style.width = '0%';

    console.log('Started listening for status updates via SSE');

    // Close existing connection if any
    if (uploadEventSource) {
        uploadEventSource.close();
    }

    // Connect to SSE stream
    const streamUrl = `${API_BASE}/uploads/${currentSession.id}/upload-stream`;
    uploadEventSource = new EventSource(streamUrl);

    uploadEventSource.addEventListener('connected', (e) => {
        console.log('SSE connected for upload progress');
    });

    uploadEventSource.addEventListener('progress', (e) => {
        const data = JSON.parse(e.data);
        console.log('Upload progress:', data);

        statusDiv.textContent = data.message;
        progressFill.style.width = `${data.progress}%`;
        progressFill.textContent = `${data.progress}%`;
    });

    uploadEventSource.addEventListener('complete', async (e) => {
        const data = JSON.parse(e.data);
        console.log('Upload complete:', data);

        uploadEventSource.close();
        uploadEventSource = null;

        // Complete the progress bar
        progressFill.style.width = '100%';
        progressFill.textContent = '100%';
        statusDiv.textContent = data.message;

        // Reload session info
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}`);
        currentSession = await response.json();
        updateSessionInfo();

        if (currentSession.status === 'awaiting_alignment') {
            await prepareAlignment();
            return;
        }

        // Show final message for 2 seconds before navigating
        setTimeout(() => {
            navigateToSection(getNextSectionForStatus(currentSession.status));
        }, 2000);
    });

    uploadEventSource.addEventListener('error', (e) => {
        console.error('SSE error:', e);
        if (uploadEventSource && uploadEventSource.readyState === EventSource.CLOSED) {
            console.log('SSE connection closed');
            uploadEventSource = null;
        } else {
            statusDiv.textContent = 'Connection error - please refresh';
        }
    });
}

async function prepareAlignment() {
    if (!currentSession) return;

    try {
        listenForStatusUpdates();
        document.getElementById('upload-status').textContent = 'Preparing alignment...';

        navigateToSection('upload-section');
        const response = await fetch(`${API_BASE}/uploads/${currentSession.id}/prepare-alignment`, {
            method: 'POST'
        });
        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || 'Failed to prepare alignment');
        }

        if (uploadEventSource) {
            uploadEventSource.close();
            uploadEventSource = null;
        }

        const sessionResponse = await fetch(`${API_BASE}/sessions/${currentSession.id}`);
        currentSession = await sessionResponse.json();
        updateSessionInfo();

        if (result.composites) {
            console.log('Showing alignment interface with', Object.keys(result.composites).length, 'pages');
            showAlignmentInterface(result.composites, result.page_dimensions, result.num_exams, result.suggested_split_points);
        } else {
            listenForStatusUpdates();
            document.getElementById('upload-status').textContent = result.message;
        }
    } catch (error) {
        console.error('Failed to prepare alignment:', error);
        alert(`Failed to prepare alignment: ${error.message}`);
        if (uploadEventSource) {
            uploadEventSource.close();
            uploadEventSource = null;
        }
    }
}

// Show alignment interface for manual split point selection
let splitPoints = {};
let compositeData = null;
const ALIGNMENT_DEFAULT_DISPLAY_WIDTH = 900;

function showAlignmentInterface(composites, pageDimensions, numExams, suggestedSplitPoints = null) {
    // This view can be entered again after an SSE reconnect or session
    // refresh.  Remove a prior render so composite pages are never appended
    // twice beneath the same upload status area.
    document.getElementById('alignment-pages-container')?.remove();
    document.getElementById('alignment-bottom-controls')?.remove();

    compositeData = {
        composites: composites,
        page_dimensions: pageDimensions,
        num_exams: numExams
    };
    splitPoints = {};
    if (suggestedSplitPoints) {
        Object.entries(suggestedSplitPoints).forEach(([pageNum, points]) => {
            splitPoints[parseInt(pageNum, 10)] = points.map(y => Math.round(y));
        });
    }

    // Hide upload area, show alignment interface
    document.getElementById('upload-area').style.display = 'none';

    const container = document.getElementById('upload-progress-container');
    container.style.display = 'block';

    const statusDiv = document.getElementById('upload-status');
    statusDiv.innerHTML = `
        <h3>Manual Exam Alignment</h3>
        <p>Click on the composite images below to mark where questions should be split.</p>
        <p><strong>Instructions:</strong></p>
        <ul style="text-align: left; margin: 10px 0;">
            <li><strong>Click</strong> on the image to add a split line</li>
            <li><strong>Click</strong> a red line to remove it</li>
            <li>Split lines mark the <strong>top</strong> of each question</li>
        </ul>
        <div style="background: #eff6ff; padding: 10px; border-radius: 6px; margin: 10px 0;">
            <label style="display: flex; align-items: center; gap: 8px; cursor: pointer;">
                <input type="checkbox" id="skip-first-region-checkbox" checked>
                <span style="color: var(--gray-700);">Skip first region (header/name area)</span>
            </label>
            <small style="display: block; margin-top: 5px; color: var(--gray-600);">
                ℹ️ The first split line usually marks the header/title area, not a question. Leave this checked to skip it.
            </small>
        </div>
        <div style="background: #eff6ff; padding: 10px; border-radius: 6px; margin: 10px 0;">
            <label style="display: flex; align-items: center; gap: 8px; cursor: pointer;">
                <input type="checkbox" id="last-page-blank-checkbox">
                <span style="color: var(--gray-700);">Last page is blank</span>
            </label>
            <small style="display: block; margin-top: 5px; color: var(--gray-600);">
                ℹ️ Check this if the last page is blank (common with odd-numbered page counts). The last page will be skipped during processing.
            </small>
        </div>
        <div style="background: #fef3c7; padding: 10px; border-radius: 6px; margin: 10px 0;">
            <strong style="color: var(--gray-800);">📄 Multi-page questions:</strong>
            <p style="color: var(--gray-700); margin: 5px 0; font-size: 14px;">
                Questions can span multiple pages. Use the checkboxes between pages to explicitly break questions at page boundaries when needed.
            </p>
            <label style="display: flex; align-items: center; gap: 8px; cursor: pointer; margin-top: 10px;">
                <input type="checkbox" id="break-all-boundaries-checkbox" checked>
                <span style="color: var(--gray-800); font-weight: 500;">Break all page boundaries (questions don't span pages)</span>
            </label>
        </div>
        <div style="display: flex; gap: 10px; margin-top: 15px;">
            <button id="submit-alignment-btn" class="btn btn-primary">Submit Split Points & Process Exams</button>
            <button id="cancel-alignment-btn" class="btn btn-secondary">Cancel</button>
        </div>
    `;

    // Clear and populate progress area with composite images
    const progressFill = document.getElementById('upload-progress-fill');
    progressFill.innerHTML = '';

    const pagesContainer = document.createElement('div');
    pagesContainer.id = 'alignment-pages-container';
    pagesContainer.style.marginTop = '20px';

    const pageNumbers = Object.keys(composites).map(n => parseInt(n)).sort((a, b) => a - b);

    for (let i = 0; i < pageNumbers.length; i++) {
        const pageNum = pageNumbers[i];
        const imageBase64 = composites[pageNum];

        const pageSection = createAlignmentPageSection(pageNum, imageBase64);
        pagesContainer.appendChild(pageSection);

        // Add page boundary control between pages (not after last page)
        if (i < pageNumbers.length - 1) {
            const nextPageNum = pageNumbers[i + 1];
            const boundaryControl = createPageBoundaryControl(pageNum, nextPageNum);
            pagesContainer.appendChild(boundaryControl);
        }
    }

    container.appendChild(pagesContainer);

    // Add bottom controls with second "last page blank" checkbox
    const bottomControls = document.createElement('div');
    bottomControls.id = 'alignment-bottom-controls';
    bottomControls.style.cssText = 'margin: 20px; text-align: center;';
    bottomControls.innerHTML = `
        <div style="background: #eff6ff; padding: 10px; border-radius: 6px; margin: 10px auto; max-width: 600px;">
            <label style="display: flex; align-items: center; gap: 8px; cursor: pointer;">
                <input type="checkbox" id="last-page-blank-checkbox-bottom">
                <span style="color: var(--gray-700);">Last page is blank</span>
            </label>
            <small style="display: block; margin-top: 5px; color: var(--gray-600);">
                ℹ️ Check this if the last page is blank (common with odd-numbered page counts). The last page will be skipped during processing.
            </small>
        </div>
        <div style="display: flex; gap: 10px; justify-content: center; margin-top: 15px;">
            <button id="submit-alignment-bottom-btn" class="btn btn-primary">Submit Split Points & Process Exams</button>
            <button id="go-to-top-btn" class="btn btn-secondary">↑ Go to Top</button>
        </div>
    `;
    container.appendChild(bottomControls);

    // Setup button handlers
    document.getElementById('submit-alignment-btn').onclick = submitAlignment;
    document.getElementById('submit-alignment-bottom-btn').onclick = submitAlignment;
    document.getElementById('cancel-alignment-btn').onclick = cancelAlignment;
    document.getElementById('go-to-top-btn').onclick = () => {
        window.scrollTo({ top: 0, behavior: 'smooth' });
    };

    // Sync the two "last page blank" checkboxes
    const topCheckbox = document.getElementById('last-page-blank-checkbox');
    const bottomCheckbox = document.getElementById('last-page-blank-checkbox-bottom');

    topCheckbox.addEventListener('change', (e) => {
        bottomCheckbox.checked = e.target.checked;
    });

    bottomCheckbox.addEventListener('change', (e) => {
        topCheckbox.checked = e.target.checked;
    });

    // Handle "break all boundaries" checkbox
    const breakAllCheckbox = document.getElementById('break-all-boundaries-checkbox');
    breakAllCheckbox.addEventListener('change', (e) => {
        const shouldBreak = e.target.checked;

        // Loop through all page boundary checkboxes and set their state
        for (let i = 0; i < pageNumbers.length - 1; i++) {
            const currentPageNum = pageNumbers[i];
            const nextPageNum = pageNumbers[i + 1];
            const boundaryCheckbox = document.getElementById(`page-boundary-${currentPageNum}-${nextPageNum}`);

            if (boundaryCheckbox && boundaryCheckbox.checked !== shouldBreak) {
                boundaryCheckbox.checked = shouldBreak;
                // Trigger the change event to update the visual lines
                boundaryCheckbox.dispatchEvent(new Event('change'));
            }
        }
    });

    // Default to breaking all page boundaries.
    breakAllCheckbox.dispatchEvent(new Event('change'));
}

function createPageBoundaryControl(currentPageNum, nextPageNum) {
    const control = document.createElement('div');
    control.style.cssText = 'background: #f3f4f6; border: 2px dashed var(--gray-300); padding: 15px; margin: 20px 0; text-align: center; border-radius: 8px;';

    const label = document.createElement('label');
    label.style.cssText = 'display: inline-flex; align-items: center; gap: 10px; cursor: pointer; font-weight: 500; color: var(--gray-800);';

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.id = `page-boundary-${currentPageNum}-${nextPageNum}`;
    checkbox.style.cssText = 'width: 18px; height: 18px; cursor: pointer;';

    const labelText = document.createElement('span');
    labelText.textContent = `Break question at page boundary (between Page ${currentPageNum + 1} and Page ${nextPageNum + 1})`;

    // Handle checkbox change
    checkbox.addEventListener('change', (e) => {
        if (e.target.checked) {
            // Add split at end of current page (which is same as start of next page)
            const pageDims = compositeData.page_dimensions[currentPageNum];
            const pageHeight = pageDims.height;

            // Add to current page at the very bottom
            if (!splitPoints[currentPageNum]) {
                splitPoints[currentPageNum] = [];
            }

            // Check if split already exists at page boundary
            if (!splitPoints[currentPageNum].includes(pageHeight)) {
                splitPoints[currentPageNum].push(pageHeight);
                splitPoints[currentPageNum].sort((a, b) => a - b);

                // Update visual lines for current page (bottom)
                const canvas = document.getElementById(`alignment-canvas-${currentPageNum}`);
                const canvasContainer = canvas.parentElement;
                updateSplitLines(currentPageNum, canvasContainer, canvas);

                // Also add a cosmetic split at the top of the next page (y=0)
                if (!splitPoints[nextPageNum]) {
                    splitPoints[nextPageNum] = [];
                }
                if (!splitPoints[nextPageNum].includes(0)) {
                    splitPoints[nextPageNum].push(0);
                    splitPoints[nextPageNum].sort((a, b) => a - b);

                    // Update visual lines for next page (top)
                    const nextCanvas = document.getElementById(`alignment-canvas-${nextPageNum}`);
                    const nextCanvasContainer = nextCanvas.parentElement;
                    updateSplitLines(nextPageNum, nextCanvasContainer, nextCanvas);
                }
            }
        } else {
            // Remove split at page boundary
            const pageDims = compositeData.page_dimensions[currentPageNum];
            const pageHeight = pageDims.height;

            if (splitPoints[currentPageNum]) {
                splitPoints[currentPageNum] = splitPoints[currentPageNum].filter(y => y !== pageHeight);
                if (splitPoints[currentPageNum].length === 0) {
                    delete splitPoints[currentPageNum];
                }

                // Update visual lines for current page
                const canvas = document.getElementById(`alignment-canvas-${currentPageNum}`);
                const canvasContainer = canvas.parentElement;
                updateSplitLines(currentPageNum, canvasContainer, canvas);
            }

            // Also remove the split at the top of next page (y=0)
            if (splitPoints[nextPageNum]) {
                splitPoints[nextPageNum] = splitPoints[nextPageNum].filter(y => y !== 0);
                if (splitPoints[nextPageNum].length === 0) {
                    delete splitPoints[nextPageNum];
                }

                // Update visual lines for next page
                const nextCanvas = document.getElementById(`alignment-canvas-${nextPageNum}`);
                const nextCanvasContainer = nextCanvas.parentElement;
                updateSplitLines(nextPageNum, nextCanvasContainer, nextCanvas);
            }
        }
    });

    label.appendChild(checkbox);
    label.appendChild(labelText);
    control.appendChild(label);

    return control;
}

function createAlignmentPageSection(pageNum, imageBase64) {
    const section = document.createElement('div');
    section.className = 'alignment-page-section';
    section.style.cssText = 'margin-bottom: 20px; border: 1px solid var(--gray-200); border-radius: 8px; overflow: hidden;';

    const header = document.createElement('div');
    header.style.cssText = 'background: var(--primary-color); color: white; padding: 15px; font-weight: bold;';
    header.textContent = `Page ${pageNum + 1}`;

    const canvasContainer = document.createElement('div');
    canvasContainer.style.cssText = 'position: relative; margin: 20px auto; cursor: crosshair; width: fit-content; max-width: 100%;';

    const canvas = document.createElement('canvas');
    canvas.id = `alignment-canvas-${pageNum}`;
    canvas.style.cssText = 'display: block; border: 1px solid var(--gray-200); max-width: 100%; height: auto;';

    const img = new Image();
    img.onload = () => {
        canvas.width = img.width;
        canvas.height = img.height;
        const displayWidth = Math.min(img.width, ALIGNMENT_DEFAULT_DISPLAY_WIDTH);
        canvasContainer.style.width = `${displayWidth}px`;
        canvas.style.width = `${displayWidth}px`;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0);

        if (splitPoints[pageNum]) {
            updateSplitLines(pageNum, canvasContainer, canvas);
        }
    };
    img.src = `data:image/png;base64,${imageBase64}`;

    // Click to add split line
    canvas.addEventListener('click', (e) => {
        const rect = canvas.getBoundingClientRect();
        // Get click position relative to the displayed canvas
        const clickY = e.clientY - rect.top;

        // Convert from displayed canvas coordinates to actual canvas pixel coordinates
        const canvasY = (clickY / rect.height) * canvas.height;

        // Convert from canvas pixel coordinates to PDF coordinates
        const pageDims = compositeData.page_dimensions[pageNum];
        const pdfY = Math.round((canvasY / canvas.height) * pageDims.height);

        console.log(`Click: displayY=${clickY.toFixed(1)}, canvasY=${canvasY.toFixed(1)}, pdfY=${pdfY}, canvas.height=${canvas.height}, rect.height=${rect.height.toFixed(1)}`);

        addSplitLine(pageNum, pdfY, canvasContainer, canvas);
    });

    canvasContainer.appendChild(canvas);

    const helpText = document.createElement('p');
    helpText.style.cssText = 'margin: 10px 20px; color: var(--gray-700); font-size: 14px;';
    helpText.innerHTML = `
        <strong>Click</strong> on the composite image to add split points.<br>
        <strong>Click</strong> a red line to remove it.
    `;

    section.appendChild(header);
    section.appendChild(helpText);
    section.appendChild(canvasContainer);

    return section;
}

function addSplitLine(pageNum, pdfY, container, canvas) {
    if (!splitPoints[pageNum]) {
        splitPoints[pageNum] = [];
    }

    splitPoints[pageNum].push(pdfY);
    splitPoints[pageNum].sort((a, b) => a - b);

    updateSplitLines(pageNum, container, canvas);
}

function updateSplitLines(pageNum, container, canvas) {
    // Remove existing lines
    container.querySelectorAll('.alignment-split-line').forEach(el => el.remove());

    const pageDims = compositeData.page_dimensions[pageNum];
    const rect = canvas.getBoundingClientRect();

    (splitPoints[pageNum] || []).forEach((pdfY, idx) => {
        // Convert from PDF coordinates to canvas pixel coordinates
        const canvasY = (pdfY / pageDims.height) * canvas.height;

        // Convert from canvas pixel coordinates to displayed canvas coordinates
        const displayY = (canvasY / canvas.height) * rect.height;

        const line = document.createElement('div');
        line.className = 'alignment-split-line';
        line.style.cssText = `
            position: absolute;
            left: 0;
            right: 0;
            height: 3px;
            background: red;
            cursor: pointer;
            opacity: 0.7;
            top: ${displayY}px;
        `;

        const label = document.createElement('div');
        label.style.cssText = `
            position: absolute;
            right: 5px;
            top: -20px;
            background: red;
            color: white;
            padding: 2px 8px;
            border-radius: 3px;
            font-size: 12px;
            pointer-events: none;
        `;
        label.textContent = `Split ${idx + 1}`;

        // Click to remove
        line.addEventListener('click', (e) => {
            e.stopPropagation();
            splitPoints[pageNum] = splitPoints[pageNum].filter(y => y !== pdfY);
            if (splitPoints[pageNum].length === 0) {
                delete splitPoints[pageNum];
            }
            updateSplitLines(pageNum, container, canvas);
        });

        line.addEventListener('mouseenter', () => {
            line.style.opacity = '1';
            line.style.height = '5px';
        });

        line.addEventListener('mouseleave', () => {
            line.style.opacity = '0.7';
            line.style.height = '3px';
        });

        line.appendChild(label);
        container.appendChild(line);
    });
}

// Calculate expected problem count from split points
function calculateProblemCount(splitPoints, skipFirstRegion, lastPageBlank) {
    // The backend creates a linear list of (page, y) splits, then:
    // 1. Adds (0, 0) at start if not present
    // 2. Adds (last_page, page_height) at end if not present
    // 3. Each consecutive pair of splits defines one region
    // 4. If skip_first_region=True, skip the first pair

    console.log('Problem count calculation:');
    console.log('  Split points by page:', splitPoints);
    console.log('  Skip first region:', skipFirstRegion);
    console.log('  Last page blank:', lastPageBlank);

    if (!compositeData || !compositeData.page_dimensions) {
        console.warn('Missing composite dimensions; using fallback estimate.');
        let totalSplits = 0;
        for (const pageNum in splitPoints) {
            totalSplits += splitPoints[pageNum].length;
        }
        let linearSplitsCount = totalSplits + 2;
        let regions = linearSplitsCount - 1;
        let problems = skipFirstRegion ? regions - 1 : regions;
        return Math.max(1, problems);
    }

    const pageNums = Object.keys(compositeData.page_dimensions)
        .map(n => parseInt(n, 10))
        .sort((a, b) => a - b);
    const lastPageNum = pageNums.length ? pageNums[pageNums.length - 1] : 0;

    // Build linear splits like the backend.
    let linearSplits = [];
    const boundaryTolerance = 1.0;

    for (const pageNum of pageNums) {
        const pageHeight = compositeData.page_dimensions[pageNum].height;
        const points = splitPoints[pageNum] || [];
        const sorted = [...points].sort((a, b) => a - b);
        for (const yPos of sorted) {
            if (Math.abs(yPos - pageHeight) < boundaryTolerance && pageNum < lastPageNum) {
                linearSplits.push([pageNum + 1, 0]);
            } else {
                linearSplits.push([pageNum, yPos]);
            }
        }
    }

    linearSplits.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
    const uniqueSplits = [];
    for (const split of linearSplits) {
        const last = uniqueSplits[uniqueSplits.length - 1];
        if (!last || last[0] !== split[0] || last[1] !== split[1]) {
            uniqueSplits.push(split);
        }
    }
    linearSplits = uniqueSplits;

    if (!linearSplits.length || linearSplits[0][0] !== 0 || linearSplits[0][1] !== 0) {
        linearSplits.unshift([0, 0]);
    }
    const lastPageHeight = compositeData.page_dimensions[lastPageNum].height;
    const lastSplit = [lastPageNum, lastPageHeight];
    const tail = linearSplits[linearSplits.length - 1];
    if (!tail || tail[0] !== lastSplit[0] || tail[1] !== lastSplit[1]) {
        linearSplits.push(lastSplit);
    }

    if (lastPageBlank && lastPageNum > 0) {
        linearSplits = linearSplits.filter(([page]) => page < lastPageNum);
        const secondToLast = lastPageNum - 1;
        const secondHeight = compositeData.page_dimensions[secondToLast].height;
        const expectedEnd = [secondToLast, secondHeight];
        const last = linearSplits[linearSplits.length - 1];
        if (!last || last[0] !== expectedEnd[0] || last[1] !== expectedEnd[1]) {
            linearSplits.push(expectedEnd);
        }
    }

    let regions = Math.max(0, linearSplits.length - 1);
    if (skipFirstRegion && regions > 0) {
        regions -= 1;
    }

    console.log('  Linear splits:', linearSplits);
    console.log('  Regions:', regions);

    return Math.max(1, regions);
}

async function submitAlignment() {
    try {
        // Check if we should skip the first region
        const skipFirstRegion = document.getElementById('skip-first-region-checkbox').checked;

        // Check if last page is blank
        const lastPageBlank = document.getElementById('last-page-blank-checkbox').checked;

        // Calculate expected problem count
        const problemCount = calculateProblemCount(splitPoints, skipFirstRegion, lastPageBlank);

        // Show confirmation dialog
        const confirmed = confirm(
            `Based on your split points, this will create ${problemCount} problem(s) per exam.\n\n` +
            `Is this correct?\n\n` +
            `(Click OK to proceed with processing, or Cancel to adjust your split points)`
        );

        if (!confirmed) {
            return; // User cancelled
        }

        document.getElementById('submit-alignment-btn').disabled = true;
        document.getElementById('submit-alignment-btn').textContent = 'Submitting...';
        document.getElementById('submit-alignment-bottom-btn').disabled = true;
        document.getElementById('submit-alignment-bottom-btn').textContent = 'Submitting...';

        // Convert all split points to integers (they may be floats from page dimensions)
        const splitPointsInt = {};
        for (const [pageNum, points] of Object.entries(splitPoints)) {
            splitPointsInt[pageNum] = points.map(y => Math.round(y));
        }

        // Submit split points to backend
        const response = await fetch(`${API_BASE}/uploads/${currentSession.id}/submit-alignment`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                split_points: splitPointsInt,
                skip_first_region: skipFirstRegion,
                last_page_blank: lastPageBlank
            })
        });

        if (!response.ok) {
            throw new Error('Failed to submit alignment');
        }

        // Clean up alignment interface
        document.getElementById('alignment-pages-container').remove();
        document.getElementById('upload-status').textContent = 'Processing exams with manual split points...';

        // Start listening for processing updates
        listenForStatusUpdates();

    } catch (error) {
        console.error('Failed to submit alignment:', error);
        alert('Failed to submit alignment: ' + error.message);
        document.getElementById('submit-alignment-btn').disabled = false;
        document.getElementById('submit-alignment-btn').textContent = 'Submit Split Points & Process Exams';
        document.getElementById('submit-alignment-bottom-btn').disabled = false;
        document.getElementById('submit-alignment-bottom-btn').textContent = 'Submit Split Points & Process Exams';
    }
}

function cancelAlignment() {
    if (confirm('Cancel alignment? You will need to re-upload the exams.')) {
        // Reset the upload section
        document.getElementById('upload-area').style.display = 'block';
        document.getElementById('upload-progress-container').style.display = 'none';
        document.getElementById('file-input').value = '';
        splitPoints = {};
        compositeData = null;
    }
}
