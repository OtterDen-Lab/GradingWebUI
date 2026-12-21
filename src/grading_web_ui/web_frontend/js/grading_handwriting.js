// Handwriting transcription dialog, show-in-context view, and batch
// handwriting analysis.

// Handwriting Transcription Dialog
const transcriptionDialog = document.getElementById('transcription-dialog');
const transcriptionText = document.getElementById('transcription-text');
const transcriptionActions = document.getElementById('transcription-actions');
const modelUsed = document.getElementById('model-used');
const closeTranscription = document.getElementById('close-transcription');
const decipherBtn = document.getElementById('decipher-btn');
const decipherAllBtn = document.getElementById('decipher-all-btn');
const decipherAllStatus = document.getElementById('decipher-all-status');
const handwritingBatchDialog = document.getElementById('handwriting-batch-dialog');
const handwritingBatchModel = document.getElementById('handwriting-batch-model');
const handwritingBatchOverwrite = document.getElementById('handwriting-batch-overwrite');
const handwritingBatchCancel = document.getElementById('handwriting-batch-cancel');
const handwritingBatchStart = document.getElementById('handwriting-batch-start');
const handwritingBatchRetryFailed = document.getElementById('handwriting-batch-retry-failed');
const handwritingBatchTitle = document.getElementById('handwriting-batch-title');
const handwritingBatchDescription = document.getElementById('handwriting-batch-description');
const handwritingBatchOptions = document.getElementById('handwriting-batch-options');
const handwritingBatchProgress = document.getElementById('handwriting-batch-progress');
const handwritingBatchOverallLabel = document.getElementById('handwriting-batch-overall-label');
const handwritingBatchOverallFill = document.getElementById('handwriting-batch-overall-fill');
const handwritingBatchTiming = document.getElementById('handwriting-batch-timing');
const handwritingBatchBuckets = document.getElementById('handwriting-batch-buckets');
let transcriptionModelOptions = null;
let completedHandwritingBatch = null;

async function getTranscriptionModelLabel(selection) {
    try {
        if (!transcriptionModelOptions) {
            const [settingsResponse, modelsResponse] = await Promise.all([
                fetch(`${API_BASE}/ai-settings`, {credentials: 'include'}),
                fetch(`${API_BASE}/ai-settings/models`, {credentials: 'include'}),
            ]);
            if (settingsResponse.ok) {
                transcriptionModelOptions = await settingsResponse.json();
                transcriptionModelOptions.models = modelsResponse.ok
                    ? (await modelsResponse.json()).models : [];
            }
        }
        const configured = transcriptionModelOptions?.default_model;
        if (selection === 'default') {
            return configured?.model_id
                ? `default → ${configured.model_id}` : 'configured default model';
        }
        return `Bifrost: ${selection.replace(/^bifrost:/, '')}`;
    } catch (_error) {
        return 'configured model';
    }
}

// Cache for transcriptions: { problemId: { standard: {text, model}, premium: {text, model} } }
const transcriptionCache = {};

// Make dialog draggable
let isDragging = false;
let dragOffsetX = 0;
let dragOffsetY = 0;

document.querySelector('.transcription-header').addEventListener('mousedown', (e) => {
    if (e.target.classList.contains('transcription-close')) return;
    isDragging = true;
    const rect = transcriptionDialog.getBoundingClientRect();
    dragOffsetX = e.clientX - rect.left;
    dragOffsetY = e.clientY - rect.top;
    transcriptionDialog.style.transform = 'none';
});

document.addEventListener('mousemove', (e) => {
    if (!isDragging) return;
    transcriptionDialog.style.left = (e.clientX - dragOffsetX) + 'px';
    transcriptionDialog.style.top = (e.clientY - dragOffsetY) + 'px';
});

document.addEventListener('mouseup', () => {
    isDragging = false;
});

// Close dialog
closeTranscription.addEventListener('click', () => {
    transcriptionDialog.style.display = 'none';
});

// Problem payloads (including prefetched ones) carry the stored default
// transcription; use it instead of a /decipher round trip.
function seedTranscriptionCacheFromProblem(problem) {
    const text = problem?.transcription;
    if (!problem?.id || typeof text !== 'string' || !text.trim()) return;
    if (transcriptionCache[problem.id]?.default) return;
    transcriptionCache[problem.id] = transcriptionCache[problem.id] || {};
    transcriptionCache[problem.id].default = {
        text,
        model: problem.transcription_model || 'cached'
    };
}

// Function to fetch transcription (with caching)
async function fetchTranscription(problemId, model = 'default') {
    // Keep the configured default separate from explicit tier retries.
    const cacheKey = model === 'default' ? 'default' : model;
    if (cacheKey === 'default' && currentProblem?.id === problemId) {
        seedTranscriptionCacheFromProblem(currentProblem);
    }

    // Check cache first
    if (transcriptionCache[problemId] && transcriptionCache[problemId][cacheKey]) {
        console.log(`Using cached ${cacheKey} transcription for problem ${problemId}`);
        return transcriptionCache[problemId][cacheKey];
    }

    console.log(`Fetching new ${model} transcription for problem ${problemId}`);

    // Fetch from API
    const url = `${API_BASE}/problems/${problemId}/decipher?model=${model}`;
    const response = await fetch(url, { method: 'POST' });

    if (!response.ok) {
        let detail = 'Transcription failed';
        try {
            const errorPayload = await response.json();
            if (errorPayload?.detail) {
                detail = errorPayload.detail;
            }
        } catch (_error) {
            // Keep default detail
        }
        throw new Error(detail);
    }

    const data = await response.json();

    // Cache the result
    if (!transcriptionCache[problemId]) {
        transcriptionCache[problemId] = {};
    }
    transcriptionCache[problemId][cacheKey] = {
        text: data.transcription,
        model: data.model
    };

    console.log(`Cached ${cacheKey} transcription for problem ${problemId}`);

    return transcriptionCache[problemId][cacheKey];
}

// Function to display transcription in dialog
function displayTranscription(transcription) {
    transcriptionText.textContent = transcription.text;
    transcriptionText.style.color = '';
    renderTranscriptionModelPicker();
    document.getElementById('model-used').textContent = `Model used: ${transcription.model}`;
}

async function renderTranscriptionModelPicker() {
    transcriptionActions.style.display = 'block';
    transcriptionActions.innerHTML = '<small>Try another Bifrost model: </small><select id="retry-bifrost-model"><option value="default">Configured default</option></select> <button id="retry-bifrost-btn" class="btn btn-secondary">Transcribe</button><div id="model-used" style="margin-top:10px;font-size:13px;color:var(--gray-700);font-style:italic"></div>';
    const select = document.getElementById('retry-bifrost-model');
    await getTranscriptionModelLabel('default');
    for (const model of transcriptionModelOptions?.models || []) {
        const option = document.createElement('option');
        option.value = `bifrost:${model.id}`;
        option.textContent = model.display_name || model.id;
        select.append(option);
    }
    document.getElementById('retry-bifrost-btn').onclick = () => retryWithModel(select.value);
}

// Function to retry transcription with a specific model
async function retryWithModel(model) {
    if (!currentProblem) return;

    const modelLabel = await getTranscriptionModelLabel(model);

    // Show loading state
    transcriptionText.textContent = `Transcribing with ${modelLabel}...`;
    transcriptionActions.style.display = 'none';

    try {
        const transcription = await fetchTranscription(currentProblem.id, model);
        displayTranscription(transcription);
    } catch (error) {
        console.error(`Failed to decipher with ${model}:`, error);
        transcriptionText.textContent = `Failed to transcribe with ${modelLabel}. ${error.message}`;
        transcriptionText.style.color = 'var(--danger-color)';
        // Show buttons again so user can retry
        transcriptionActions.style.display = 'block';
    }
}

// Function to update transcription dialog when problem changes
async function updateTranscriptionDialog() {
    if (!currentProblem) {
        transcriptionDialog.style.display = 'none';
        return;
    }

    // Check if we have a cached transcription for this problem's configured default.
    const cacheKey = 'default';
    if (currentProblem.id) seedTranscriptionCacheFromProblem(currentProblem);
    if (transcriptionCache[currentProblem.id] && transcriptionCache[currentProblem.id][cacheKey]) {
        // Show cached transcription immediately
        console.log(`Showing cached transcription for problem ${currentProblem.id}`);
        displayTranscription(transcriptionCache[currentProblem.id][cacheKey]);
    } else {
        // No cache - fetch using the server-side configured default.
        console.log(`No cache found, fetching new transcription for problem ${currentProblem.id}`);
        transcriptionText.textContent = `Transcribing handwriting with ${await getTranscriptionModelLabel('default')}...`;
        transcriptionActions.style.display = 'none';

        try {
            const transcription = await fetchTranscription(currentProblem.id, 'default');
            displayTranscription(transcription);
        } catch (error) {
            console.error('Failed to auto-fetch transcription:', error);
            transcriptionText.innerHTML = `<div style="color: var(--danger-color);">Failed to transcribe handwriting. ${error.message}</div>`;
            transcriptionActions.style.display = 'block';
        }
    }
}

// Show in Context button
const showContextBtn = document.getElementById('show-context-btn');
const contextDialog = document.getElementById('context-dialog');
const closeContext = document.getElementById('close-context');
const contextPageImage = document.getElementById('context-page-image');
const contextHighlight = document.getElementById('context-highlight');

showContextBtn.addEventListener('click', async () => {
    if (!currentProblem) {
        alert('No problem loaded');
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/problems/${currentProblem.id}/context`);

        if (!response.ok) {
            if (response.status === 400) {
                alert('Context view not available for this problem (uses legacy storage)');
            } else {
                throw new Error(`Failed to fetch context: ${response.statusText}`);
            }
            return;
        }

        const data = await response.json();

        // Display the full page image
        contextPageImage.src = `data:image/png;base64,${data.page_image}`;

        // Wait for image to load before positioning highlight
        contextPageImage.onload = () => {
            const imgNaturalHeight = contextPageImage.naturalHeight;
            const imgNaturalWidth = contextPageImage.naturalWidth;
            const displayHeight = contextPageImage.offsetHeight;
            const displayWidth = contextPageImage.offsetWidth;

            // Scale region coordinates to displayed image size
            const scaleY = displayHeight / imgNaturalHeight;

            const highlightTop = data.problem_region.y_start * scaleY;
            const highlightHeight = (data.problem_region.y_end - data.problem_region.y_start) * scaleY;

            // Position the highlight box
            contextHighlight.style.top = `${highlightTop}px`;
            contextHighlight.style.left = '0px';
            contextHighlight.style.width = `${displayWidth}px`;
            contextHighlight.style.height = `${highlightHeight}px`;
        };

        // Show the dialog
        contextDialog.style.display = 'flex';

    } catch (error) {
        console.error('Failed to show context:', error);
        alert('Failed to load context view. Please try again.');
    }
});

closeContext.addEventListener('click', () => {
    contextDialog.style.display = 'none';
});

// Close on background click
contextDialog.addEventListener('click', (e) => {
    if (e.target === contextDialog) {
        contextDialog.style.display = 'none';
    }
});

// Decipher handwriting button (uses the server-side configured default)
decipherBtn.addEventListener('click', async () => {
    if (!currentProblem) {
        alert('No problem loaded');
        return;
    }

    // Show dialog with loading state
    transcriptionText.textContent = `Transcribing handwriting with ${await getTranscriptionModelLabel('default')}...`;
    transcriptionActions.style.display = 'none';
    transcriptionDialog.style.display = 'flex';

    try {
        // Default is resolved for this user at request time.
        const transcription = await fetchTranscription(currentProblem.id, 'default');
        displayTranscription(transcription);
    } catch (error) {
        console.error('Failed to decipher handwriting:', error);
        transcriptionText.innerHTML = `<div style="color: var(--danger-color);">Failed to transcribe handwriting. ${error.message}</div>`;

        renderTranscriptionModelPicker();
    }
});

async function watchHandwritingAnalysis(sessionId, problemNumber, jobId) {
    const response = await fetch(
        `${API_BASE}/problems/session/${sessionId}/${problemNumber}/decipher-all/${jobId}`
    );
    if (!response.ok) throw new Error('Unable to check handwriting-analysis progress');
    const job = await response.json();
    // The user may have navigated to another problem while the job runs.
    // Stop polling rather than reviving a status message for the old problem.
    if (String(currentSession?.id) !== String(sessionId) ||
        String(currentProblemNumber) !== String(problemNumber)) {
        return true;
    }
    decipherAllStatus.dataset.sessionId = String(sessionId);
    decipherAllStatus.dataset.problemNumber = String(problemNumber);
    const blankSummary = `; ${job.reported_blank || 0} blank`;
    const irrelevantSummary = `; ${job.reported_irrelevant || 0} irrelevant`;
    const incompleteSummary = job.classification_incomplete
        ? `; ${job.classification_incomplete} secondary classifications unavailable` : '';
    const classifiedNonRelevant = (job.reported_blank || 0) +
        (job.reported_irrelevant || 0);
    // Infer this for a batch already running during an app upgrade, whose
    // in-memory job record does not yet have reported_relevant.
    const relevantCount = job.reported_relevant ??
        Math.max((job.succeeded || 0) - classifiedNonRelevant, 0);
    const relevantSummary = `; ${relevantCount} relevant`;
    const failureSummary = job.failed ? `; ${job.failed} failed` : '';
    decipherAllStatus.textContent = job.status === 'completed'
        ? `Complete: ${job.succeeded}/${job.total} analyzed${relevantSummary}${irrelevantSummary}${blankSummary}${incompleteSummary}${failureSummary}`
        : `Analyzing: ${job.processed}/${job.total}${relevantSummary}${irrelevantSummary}${blankSummary}${incompleteSummary}${failureSummary}`;
    if (job.status === 'completed') {
        completedHandwritingBatch = { sessionId, problemNumber, jobId };
    }
    renderHandwritingBatchProgress(job);
    return job.status === 'completed';
}

function renderHandwritingBatchProgress(job) {
    const total = Math.max(Number(job.total) || 0, 1);
    const processed = Number(job.processed) || 0;
    const relevant = Number(job.reported_relevant) || 0;
    const irrelevant = Number(job.reported_irrelevant) || 0;
    const blank = Number(job.reported_blank) || 0;
    const unavailable = Number(job.classification_incomplete) || 0;
    const failed = Number(job.failed) || 0;
    const failedOrUnavailable = failed + unavailable;
    const complete = job.status === 'completed';
    const bucketRows = [
        ['Relevant', relevant, '#15803d'],
        ['Irrelevant', irrelevant, '#b91c1c'],
        ['Blank', blank, '#4b5563'],
        ['Failed / unavailable', failedOrUnavailable, '#b45309'],
    ];

    handwritingBatchOverallLabel.textContent = `${processed} / ${job.total || 0}`;
    handwritingBatchOverallFill.style.width = `${Math.min((processed / total) * 100, 100)}%`;
    handwritingBatchOverallFill.style.backgroundColor = '#2563eb';
    const averageSeconds = Number(job.average_item_seconds);
    const remainingSeconds = Number(job.estimated_remaining_seconds);
    if (complete) {
        handwritingBatchTiming.textContent = Number.isFinite(averageSeconds)
            ? `Average latency: ${formatHandwritingDuration(averageSeconds)} per response.`
            : '';
    } else if (processed > 0 && Number.isFinite(averageSeconds) && Number.isFinite(remainingSeconds)) {
        handwritingBatchTiming.textContent =
            `Average latency: ${formatHandwritingDuration(averageSeconds)} per response; ` +
            `estimated ${formatHandwritingDuration(remainingSeconds)} remaining.`;
    } else {
        handwritingBatchTiming.textContent = 'Estimating time remaining after the first response…';
    }
    handwritingBatchBuckets.innerHTML = bucketRows.map(([label, count, color]) => `
        <div>
            <div style="display:flex;justify-content:space-between;gap:12px;font-size:13px;margin-bottom:3px;">
                <span>${label}</span><strong>${count}</strong>
            </div>
            <div style="height:8px;background:var(--gray-200);border-radius:999px;overflow:hidden;">
                <div style="height:100%;width:${processed ? Math.min((count / processed) * 100, 100) : 0}%;background:${color};transition:width 180ms ease;"></div>
            </div>
        </div>
    `).join('');

    if (complete) {
        handwritingBatchTitle.textContent = 'Handwriting Analysis Complete';
        handwritingBatchDescription.textContent = 'Review the summary, then select Done to refresh the current response.';
        handwritingBatchCancel.textContent = 'Done';
        handwritingBatchCancel.style.display = '';
        handwritingBatchRetryFailed.style.display = failed ? '' : 'none';
        handwritingBatchStart.style.display = 'none';
    }
}

function formatHandwritingDuration(seconds) {
    if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)}s`;
    const minutes = Math.floor(seconds / 60);
    const remaining = Math.round(seconds % 60);
    return remaining ? `${minutes}m ${remaining}s` : `${minutes}m`;
}

function clearStaleHandwritingBatchStatus() {
    if (!decipherAllStatus?.textContent) return;
    if (decipherAllStatus.dataset.sessionId !== String(currentSession?.id) ||
        decipherAllStatus.dataset.problemNumber !== String(currentProblemNumber)) {
        decipherAllStatus.textContent = '';
        delete decipherAllStatus.dataset.sessionId;
        delete decipherAllStatus.dataset.problemNumber;
    }
}

async function openHandwritingBatchDialog() {
    if (!currentSession?.id || !currentProblemNumber) {
        alert('Choose a problem first.');
        return;
    }

    handwritingBatchDialog.style.display = 'flex';
    completedHandwritingBatch = null;
    handwritingBatchTitle.textContent = 'Analyze All Handwriting';
    handwritingBatchDescription.textContent = 'Analyze all submissions for the current problem, including responses marked blank.';
    handwritingBatchOptions.style.display = '';
    handwritingBatchProgress.style.display = 'none';
    handwritingBatchCancel.textContent = 'Cancel';
    handwritingBatchRetryFailed.style.display = 'none';
    handwritingBatchStart.style.display = '';
    handwritingBatchModel.innerHTML = '<option value="default">Configured default</option>';
    await getTranscriptionModelLabel('default');
    for (const model of transcriptionModelOptions?.models || []) {
        const option = document.createElement('option');
        option.value = `bifrost:${model.id}`;
        option.textContent = model.display_name || model.id;
        handwritingBatchModel.append(option);
    }
}

function closeHandwritingBatchDialog() {
    handwritingBatchDialog.style.display = 'none';
}

async function refreshCurrentProblemAfterHandwritingBatch() {
    if (!currentProblem?.id) return;
    const response = await fetch(`${API_BASE}/problems/${currentProblem.id}`);
    if (!response.ok) throw new Error('Unable to refresh the current response');
    currentProblem = await response.json();
    seedGradingTally(currentProblem);
    displayCurrentProblem();
}

// Queue every response for the current question, including ones marked blank.
// Existing transcriptions are retained unless the overwrite option is selected.
async function startHandwritingBatch() {
    if (!currentSession?.id || !currentProblemNumber) return;

    const problemNumber = Number(currentProblemNumber);
    const sessionId = currentSession.id;
    const overwrite = handwritingBatchOverwrite.checked;
    const model = handwritingBatchModel.value;

    const originalLabel = decipherAllBtn.textContent;
    decipherAllBtn.disabled = true;
    decipherAllBtn.textContent = 'Queueing…';
    handwritingBatchStart.disabled = true;
    try {
        const response = await fetch(
            `${API_BASE}/problems/session/${sessionId}/${problemNumber}/decipher-all?model=${encodeURIComponent(model)}&overwrite=${overwrite}`,
            { method: 'POST' }
        );
        if (!response.ok) {
            const payload = await response.json().catch(() => ({}));
            throw new Error(payload.detail || 'Unable to queue handwriting analysis');
        }
        const result = await response.json();
        decipherAllStatus.dataset.sessionId = String(sessionId);
        decipherAllStatus.dataset.problemNumber = String(problemNumber);
        handwritingBatchOptions.style.display = 'none';
        handwritingBatchProgress.style.display = '';
        handwritingBatchCancel.style.display = 'none';
        handwritingBatchRetryFailed.style.display = 'none';
        handwritingBatchStart.style.display = 'none';
        renderHandwritingBatchProgress({
            status: 'running', total: result.queued, processed: 0,
            reported_relevant: 0, reported_irrelevant: 0, reported_blank: 0,
            classification_incomplete: 0, failed: 0, average_item_seconds: null,
            estimated_remaining_seconds: null,
        });
        decipherAllStatus.textContent = result.queued
            ? `Queued: 0/${result.queued}`
            : 'Complete: nothing to analyze';
        if (result.queued) {
            const timer = setInterval(async () => {
                try {
                    if (await watchHandwritingAnalysis(
                        sessionId, problemNumber, result.job_id)) {
                        clearInterval(timer);
                    }
                } catch (error) {
                    clearInterval(timer);
                    console.error('Failed to check handwriting-analysis progress:', error);
                    decipherAllStatus.textContent = error.message;
                    handwritingBatchDescription.textContent = error.message;
                    handwritingBatchCancel.textContent = 'Close';
                    handwritingBatchCancel.style.display = '';
                }
            }, 1000);
        } else {
            completedHandwritingBatch = { sessionId, problemNumber };
            renderHandwritingBatchProgress({
                status: 'completed', total: 0, processed: 0,
                reported_relevant: 0, reported_irrelevant: 0, reported_blank: 0,
                classification_incomplete: 0, failed: 0, average_item_seconds: null,
                estimated_remaining_seconds: 0,
            });
        }
    } catch (error) {
        console.error('Failed to queue handwriting analysis:', error);
        alert(error.message);
    } finally {
        decipherAllBtn.disabled = false;
        decipherAllBtn.textContent = originalLabel;
        handwritingBatchStart.disabled = false;
    }
}

decipherAllBtn.addEventListener('click', openHandwritingBatchDialog);
handwritingBatchCancel.addEventListener('click', async () => {
    if (completedHandwritingBatch) {
        try {
            await refreshCurrentProblemAfterHandwritingBatch();
        } catch (error) {
            console.error('Failed to refresh response after handwriting analysis:', error);
            alert(error.message);
            return;
        }
    }
    closeHandwritingBatchDialog();
});
handwritingBatchRetryFailed.addEventListener('click', async () => {
    if (!completedHandwritingBatch) return;
    const { sessionId, problemNumber, jobId } = completedHandwritingBatch;
    handwritingBatchRetryFailed.disabled = true;
    try {
        const response = await fetch(
            `${API_BASE}/problems/session/${sessionId}/${problemNumber}/decipher-all/${jobId}/retry-failed`,
            { method: 'POST' }
        );
        const result = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(result.detail || 'Unable to re-run failed responses');

        completedHandwritingBatch = null;
        handwritingBatchTitle.textContent = 'Re-running Failed Handwriting Analysis';
        handwritingBatchDescription.textContent = 'Retrying only the responses that failed in the previous run.';
        handwritingBatchCancel.style.display = 'none';
        handwritingBatchRetryFailed.style.display = 'none';
        decipherAllStatus.textContent = `Retrying: 0/${result.queued}`;
        renderHandwritingBatchProgress({
            status: 'running', total: result.queued, processed: 0,
            reported_relevant: 0, reported_irrelevant: 0, reported_blank: 0,
            classification_incomplete: 0, failed: 0, average_item_seconds: null,
            estimated_remaining_seconds: null,
        });

        const timer = setInterval(async () => {
            try {
                if (await watchHandwritingAnalysis(sessionId, problemNumber, result.job_id)) {
                    clearInterval(timer);
                }
            } catch (error) {
                clearInterval(timer);
                console.error('Failed to check handwriting retry progress:', error);
                handwritingBatchDescription.textContent = error.message;
                handwritingBatchCancel.textContent = 'Close';
                handwritingBatchCancel.style.display = '';
            }
        }, 1000);
    } catch (error) {
        console.error('Failed to re-run handwriting analysis:', error);
        alert(error.message);
    } finally {
        handwritingBatchRetryFailed.disabled = false;
    }
});
handwritingBatchStart.addEventListener('click', startHandwritingBatch);
handwritingBatchDialog.addEventListener('click', () => {
    // Keep this workflow in the modal until the user chooses Cancel or Done.
});
