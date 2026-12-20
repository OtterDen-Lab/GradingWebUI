// Show-answer and explanation dialogs, and manual QR payload entry.

// =============================================================================
// SHOW ANSWER FUNCTIONALITY
// =============================================================================

const showAnswerBtn = document.getElementById('show-answer-btn');
const answerDialog = document.getElementById('answer-dialog');
const closeAnswerX = document.getElementById('close-answer-x');

// Make answer dialog draggable
let isAnswerDragging = false;
let answerDragOffsetX = 0;
let answerDragOffsetY = 0;

document.querySelector('.answer-header').addEventListener('mousedown', (e) => {
    if (e.target.classList.contains('answer-close')) return;
    isAnswerDragging = true;
    const rect = answerDialog.getBoundingClientRect();
    answerDragOffsetX = e.clientX - rect.left;
    answerDragOffsetY = e.clientY - rect.top;
    answerDialog.style.transform = 'none';
});

document.addEventListener('mousemove', (e) => {
    if (!isAnswerDragging) return;
    answerDialog.style.left = (e.clientX - answerDragOffsetX) + 'px';
    answerDialog.style.top = (e.clientY - answerDragOffsetY) + 'px';
});

document.addEventListener('mouseup', () => {
    isAnswerDragging = false;
});

// The explanation dialog has its own header; querySelector above intentionally
// targets the answer dialog's first header only.
const explanationDialog = document.getElementById('explanation-dialog');
const explanationHeader = explanationDialog?.querySelector('.answer-header');
let isExplanationDragging = false;
let explanationDragOffsetX = 0;
let explanationDragOffsetY = 0;

explanationHeader?.addEventListener('mousedown', (e) => {
    if (e.target.classList.contains('answer-close')) return;
    isExplanationDragging = true;
    const rect = explanationDialog.getBoundingClientRect();
    explanationDragOffsetX = e.clientX - rect.left;
    explanationDragOffsetY = e.clientY - rect.top;
    explanationDialog.style.transform = 'none';
});

document.addEventListener('mousemove', (e) => {
    if (!isExplanationDragging) return;
    explanationDialog.style.left = `${e.clientX - explanationDragOffsetX}px`;
    explanationDialog.style.top = `${e.clientY - explanationDragOffsetY}px`;
});

document.addEventListener('mouseup', () => {
    isExplanationDragging = false;
});

function setAnswerDialogLoadingState() {
    const answerContent = document.getElementById('answer-content');
    const answerList = document.getElementById('answer-list');
    const answerError = document.getElementById('answer-error');
    const answerMetadata = document.getElementById('answer-metadata');

    answerContent.style.display = 'block';
    answerError.style.display = 'none';
    answerList.innerHTML = '<div style="text-align: center; padding: 20px;">Loading answer...</div>';
    answerMetadata.style.display = 'none';
}

function showAnswerDialogError(message) {
    const answerContent = document.getElementById('answer-content');
    const answerError = document.getElementById('answer-error');
    answerContent.style.display = 'none';
    answerError.style.display = 'block';
    answerError.textContent = message;
}

function scrollAnswerDialogToBottom() {
    const answerContentWrapper = document.getElementById('answer-content-wrapper');
    if (answerContentWrapper) {
        answerContentWrapper.scrollTop = answerContentWrapper.scrollHeight;
    }
    if (answerDialog) {
        answerDialog.scrollTop = answerDialog.scrollHeight;
    }
}

function renderAnswerDialogData(data) {
    const answerList = document.getElementById('answer-list');
    const answerMetadata = document.getElementById('answer-metadata');

    document.getElementById('answer-question-type').textContent = data.question_type;
    document.getElementById('answer-seed').textContent = data.seed;
    document.getElementById('answer-version').textContent = data.version;
    document.getElementById('answer-max-points').textContent = data.max_points;

    const configWrapper = document.getElementById('answer-config-wrapper');
    const configSpan = document.getElementById('answer-config');
    configSpan.textContent = data.config ? JSON.stringify(data.config) : 'None';
    configWrapper.style.display = 'block';

    answerMetadata.style.display = 'block';

    if (data.answer_key_html) {
        answerList.innerHTML = `<div style="padding: 15px; background: white; border-radius: 4px;">${data.answer_key_html}</div>`;
    } else if (data.answers && data.answers.length > 0) {
        answerList.innerHTML = data.answers.map(answer => {
            let html = `<div style="margin-bottom: 15px; padding: 10px; background: white; border-radius: 4px;">`;
            html += `<div style="font-weight: 600; color: #1e40af; margin-bottom: 5px;">${answer.key}:</div>`;
            if (answer.html) {
                html += `<div style="font-size: 18px; font-family: 'Courier New', monospace;">${answer.html}</div>`;
            } else {
                html += `<div style="font-size: 18px; font-family: 'Courier New', monospace;">${answer.value}</div>`;
            }
            if (answer.tolerance !== undefined && answer.tolerance !== null) {
                html += `<div style="font-size: 12px; color: #6b7280; margin-top: 5px;">Tolerance: ±${answer.tolerance}</div>`;
            }
            html += `</div>`;
            return html;
        }).join('');
    } else {
        answerList.innerHTML = '<div style="color: #6b7280;">No answers available</div>';
    }

    if (typeof MathJax !== 'undefined') {
        MathJax.typesetPromise([answerList])
            .then(() => scrollAnswerDialogToBottom())
            .catch((err) => console.error('MathJax typesetting failed:', err));
        return;
    }

    scrollAnswerDialogToBottom();
}

// Function to update answer dialog with current problem
async function updateAnswerDialog() {
    if (!currentProblem) {
        answerDialog.style.display = 'none';
        return;
    }

    // Check if current problem has QR data
    if (!currentProblem.has_qr_data) {
        showAnswerDialogError('Answer not available for this problem (no QR code data)');
        return;
    }

    setAnswerDialogLoadingState();

    try {
        const data = await getRegeneratedAnswer(currentProblem.id);
        renderAnswerDialogData(data);

    } catch (error) {
        console.error('Failed to load answer:', error);
        showAnswerDialogError(error.message);
    }
}

// Show answer button
showAnswerBtn.addEventListener('click', async () => {
    if (!currentProblem) {
        alert('No problem loaded');
        return;
    }

    answerDialog.style.display = 'flex';
    scrollAnswerDialogToBottom();
    await updateAnswerDialog();
});

// Close answer dialog
closeAnswerX.addEventListener('click', () => {
    answerDialog.style.display = 'none';
});

// Close on background click
answerDialog.addEventListener('click', (e) => {
    if (e.target === answerDialog) {
        answerDialog.style.display = 'none';
    }
});

// =============================================================================
// MANUAL QR PAYLOAD FUNCTIONALITY
// =============================================================================

const manualQrBtn = document.getElementById('manual-qr-btn');
const manualQrDialog = document.getElementById('manual-qr-dialog');
const manualQrInput = document.getElementById('manual-qr-input');
const manualQrStatus = document.getElementById('manual-qr-status');
const manualQrCancelBtn = document.getElementById('manual-qr-cancel-btn');
const manualQrApplyBtn = document.getElementById('manual-qr-apply-btn');

function setManualQrStatus(message, isError = false) {
    manualQrStatus.style.display = 'block';
    manualQrStatus.style.color = isError ? 'var(--danger-color)' : 'var(--gray-700)';
    manualQrStatus.textContent = message;
}

function resetManualQrDialogState() {
    manualQrStatus.style.display = 'none';
    manualQrStatus.textContent = '';
    manualQrStatus.style.color = 'var(--gray-700)';
}

function closeManualQrDialog() {
    manualQrDialog.style.display = 'none';
    resetManualQrDialogState();
}

manualQrBtn.addEventListener('click', () => {
    if (!currentProblem) {
        alert('No problem loaded');
        return;
    }

    resetManualQrDialogState();
    manualQrDialog.style.display = 'flex';
    manualQrInput.focus();
});

manualQrCancelBtn.addEventListener('click', closeManualQrDialog);

manualQrDialog.addEventListener('click', (e) => {
    if (e.target === manualQrDialog) {
        closeManualQrDialog();
    }
});

manualQrApplyBtn.addEventListener('click', async () => {
    if (!currentProblem) {
        alert('No problem loaded');
        return;
    }

    const payloadText = manualQrInput.value.trim();
    if (!payloadText) {
        setManualQrStatus('Paste a decoded QR JSON payload first.', true);
        return;
    }

    const problemId = currentProblem.id;
    const problemNumber = currentProblem.problem_number;

    manualQrApplyBtn.disabled = true;
    manualQrCancelBtn.disabled = true;
    setManualQrStatus('Applying payload...');

    try {
        const response = await fetch(`${API_BASE}/problems/${problemId}/manual-qr`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ payload_text: payloadText })
        });

        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }

        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to apply manual QR payload');
        }

        invalidateRegeneratedAnswer(problemId);
        problemMaxPoints[problemNumber] = payload.max_points;

        if (currentProblem && currentProblem.id === problemId) {
            currentProblem.max_points = payload.max_points;
            currentProblem.has_qr_data = Boolean(payload.has_qr_data);
            updateMaxPointsDropdown();
            document.getElementById('show-answer-btn').style.display =
                currentProblem.has_qr_data ? 'inline-block' : 'none';

            await loadExplanation({ eager: true });
        }

        closeManualQrDialog();
        showNotification(payload.message || 'Manual QR payload applied.');
    } catch (error) {
        console.error('Failed to apply manual QR payload:', error);
        setManualQrStatus(error.message || 'Failed to apply manual QR payload.', true);
    } finally {
        manualQrApplyBtn.disabled = false;
        manualQrCancelBtn.disabled = false;
    }
});

// =============================================================================
// EXPLANATION LOADING AND AUTO-INCLUDE IN FEEDBACK
// =============================================================================

// Cache for explanations { problemId: { html?: string, markdown?: string } }
let explanationCache = {};

// Load explanation UI state, optionally warming cache for the current problem.
async function loadExplanation({ eager = false } = {}) {
    const controls = document.getElementById('explanation-controls');
    const viewBtn = document.getElementById('view-explanation-btn');

    if (!currentProblem || !currentProblem.has_qr_data) {
        // No QR data - hide explanation controls
        if (controls) controls.style.display = 'none';
        return;
    }

    if (controls) controls.style.display = 'block';
    if (viewBtn) {
        viewBtn.disabled = false;
        viewBtn.textContent = 'View Explanation';
    }

    if (!eager) {
        return;
    }

    if (viewBtn) {
        viewBtn.disabled = true;
        viewBtn.textContent = 'Loading...';
    }

    const ok = await ensureExplanationLoaded(currentProblem.id);
    if (!ok) {
        if (controls) controls.style.display = 'none';
        return;
    }

    if (viewBtn) {
        viewBtn.disabled = false;
        viewBtn.textContent = 'View Explanation';
    }
}

async function showExplanationDialog() {
    const dialog = document.getElementById('explanation-dialog');
    const content = document.getElementById('explanation-dialog-content');

    if (!currentProblem) {
        showNotification('Explanation not available for this problem.');
        return;
    }

    const problemId = currentProblem.id;
    if (!currentProblem.has_qr_data) {
        content.textContent = 'Explanation not available for this problem.';
        dialog.style.display = 'flex';
        return;
    }

    if (!explanationCache[problemId]) {
        content.innerHTML = '<div style="padding: 20px; text-align: center;">Loading explanation...</div>';
        dialog.style.display = 'flex';
        const loaded = await ensureExplanationLoaded(problemId);
        if (currentProblem?.id !== problemId || dialog.style.display !== 'flex') return;
        if (!loaded) {
            content.textContent = 'Explanation not available for this problem.';
            return;
        }
    }

    const explanation = explanationCache[problemId];
    const htmlContent = explanation.html
        ? explanation.html
        : marked.parse(explanation.markdown || '');
    content.innerHTML = htmlContent;
    dialog.style.display = 'flex';

    if (typeof MathJax !== 'undefined') {
        MathJax.typesetPromise([content]).catch((err) => console.error('MathJax typesetting failed:', err));
    }
}

document.getElementById('view-explanation-btn')?.addEventListener('click', async () => {
    await showExplanationDialog();
});

document.getElementById('close-explanation-x')?.addEventListener('click', () => {
    const dialog = document.getElementById('explanation-dialog');
    dialog.style.display = 'none';
});
