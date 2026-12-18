// This setting belongs to the entire session, independently of the selected
// problem or statistics section filter. Never reuse a value from another exam.
let feedbackFormatRequest = 0;
let feedbackFormatSaved = false;
let feedbackFormatSavingSession = null;

async function feedbackFormatResponse(response) {
    const data = await response.json().catch(() => null);
    if (!response.ok || typeof data?.markdown !== 'boolean') {
        throw new Error(data?.detail || `Could not access feedback format (HTTP ${response.status})`);
    }
    return data.markdown;
}

async function loadFeedbackFormat() {
    if (!currentSession || currentUser?.role !== 'instructor') return;
    const sessionId = currentSession.id;
    if (feedbackFormatSavingSession === sessionId) return;
    const request = ++feedbackFormatRequest;
    const toggle = document.getElementById('feedback-markdown');
    const status = document.getElementById('feedback-format-status');
    const retry = document.getElementById('feedback-format-retry');
    toggle.disabled = true;
    toggle.checked = false;
    retry.hidden = true;
    status.textContent = 'Loading feedback format…';
    try {
        const response = await fetch(`${API_BASE}/sessions/${sessionId}/feedback-format`);
        const markdown = await feedbackFormatResponse(response);
        if (currentSession?.id !== sessionId || request !== feedbackFormatRequest) return;
        feedbackFormatSaved = markdown;
        toggle.checked = markdown;
        toggle.disabled = false;
        status.textContent = '';
    } catch (error) {
        if (currentSession?.id !== sessionId || request !== feedbackFormatRequest) return;
        status.textContent = `Failed to load feedback format: ${error.message}`;
        retry.hidden = false;
    }
}

async function saveFeedbackFormat() {
    if (!currentSession || currentUser?.role !== 'instructor') return;
    const sessionId = currentSession.id;
    const request = ++feedbackFormatRequest;
    const toggle = document.getElementById('feedback-markdown');
    const status = document.getElementById('feedback-format-status');
    const previous = feedbackFormatSaved;
    feedbackFormatSavingSession = sessionId;
    toggle.disabled = true;
    status.textContent = 'Saving feedback format…';
    try {
        const response = await fetch(`${API_BASE}/sessions/${sessionId}/feedback-format?markdown=${toggle.checked}`, { method: 'PUT' });
        const markdown = await feedbackFormatResponse(response);
        if (currentSession?.id !== sessionId || request !== feedbackFormatRequest) return;
        feedbackFormatSaved = markdown;
        toggle.checked = markdown;
        status.textContent = 'Feedback format saved for this exam.';
    } catch (error) {
        if (currentSession?.id !== sessionId || request !== feedbackFormatRequest) return;
        toggle.checked = previous;
        status.textContent = `Failed to save feedback format: ${error.message}`;
    } finally {
        if (feedbackFormatSavingSession === sessionId) feedbackFormatSavingSession = null;
        if (currentSession?.id === sessionId && request === feedbackFormatRequest) toggle.disabled = false;
    }
}

document.getElementById('feedback-markdown').addEventListener('change', saveFeedbackFormat);
document.getElementById('feedback-format-retry').addEventListener('click', loadFeedbackFormat);
