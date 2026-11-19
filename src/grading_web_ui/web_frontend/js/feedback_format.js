let feedbackFormatSession = null;
async function loadFeedbackFormat() {
    const toggle = document.getElementById('feedback-markdown');
    if (!toggle || !currentSession || feedbackFormatSession === currentSession.id) return;
    const sessionId = currentSession.id;
    toggle.disabled = true;
    try {
        const response = await fetch(`${API_BASE}/sessions/${sessionId}/feedback-format`);
        if (!response.ok) throw new Error('Could not load feedback format');
        const data = await response.json();
        if (currentSession.id !== sessionId) return;
        toggle.checked = data.markdown === true;
        feedbackFormatSession = sessionId;
    } catch (error) { console.error(error); }
    finally { toggle.disabled = false; }
}
document.getElementById('feedback-markdown').addEventListener('change', async function () {
    this.disabled = true;
    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/feedback-format?markdown=${this.checked}`, {method: 'PUT'});
        if (!response.ok) throw new Error('Could not save feedback format');
    } catch (error) {
        this.checked = !this.checked;
        alert(error.message);
    } finally { this.disabled = false; }
});
