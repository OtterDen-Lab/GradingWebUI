// Core grading loop: state, prefetch, navigation, display, keyboard
// shortcuts, local progress tally, and grade submission.

// Grading interface logic

let currentProblem = null;
let currentProblemNumber = 1;
let availableProblemNumbers = [];
let lastGradedProblemNumber = null; // Track if we just graded something
let problemMaxPoints = {}; // Cache max points per problem number
let problemHistory = []; // Track navigation history for back button
let historyIndex = -1; // Current position in history
const regeneratedAnswerCache = new Map();
const regeneratedAnswerRequests = new Map();
const MAX_REGENERATED_ANSWER_CACHE = 200;
let quizGeneratorVersionStatusRequest = null;
let quizGeneratorUpdateWarningShown = false;
const regenerationSessionPrefetchStarted = new Set();
const subjectiveSettingsByProblem = new Map();
let currentSubjectiveSettings = null;
let selectedSubjectiveBucketId = null;
let selectedSubjectiveTagIds = new Set();
let activeSubjectiveBucketFilter = '';
let subjectiveAssignInFlight = false;
let gradingKeyboardShortcutsBound = false;
let problemResizeHandlersBound = false;
const subjectiveFinalizeDraftByProblem = new Map();
const subjectiveBucketDraftByProblem = new Map();
let activeSubjectiveBucketEditorProblemNumber = null;
const PREFETCH_QUEUE_TARGET = 2;
const prefetchedNextProblems = [];
let prefetchQueueInFlight = false;
let prefetchQueueProblemNumber = null;
let lastSessionStats = null;
let statsLoadedSessionId = null;
let statsSectionFilter = 'all';
let statsAvailableSections = [];
let statsCompareMode = false;
let statsCompareSectionFilter = 'all';
let statsProblemComparisonSortColumn = 'problem';
let statsProblemComparisonSortDirection = 'asc';

const DEFAULT_SUBJECTIVE_BUCKETS = [
    { id: 'above_beyond', label: 'Above and beyond', color: '#16a34a' },
    { id: 'has_everything', label: 'Has everything', color: '#2563eb' },
    { id: 'missing_little', label: 'Missing a little', color: '#f59e0b' },
    { id: 'missing_lot', label: 'Missing a lot', color: '#ef4444' },
    { id: 'off_topic', label: 'Off topic', color: '#6b7280' },
    { id: 'blank', label: 'Blank', color: '#9ca3af' }
];
const TAG_SIGNATURE_DELIMITER = '|';

function invalidateNextProblemPrefetch() {
    resetGradingTally();
    prefetchedNextProblems.length = 0;
    prefetchQueueInFlight = false;
    prefetchQueueProblemNumber = null;
}

function canPrefetchNextProblems() {
    if (!currentSession || !currentProblemNumber || activeSubjectiveBucketFilter) {
        return false;
    }
    const problemNumber = Number(currentProblemNumber);
    if (prefetchQueueProblemNumber === null) {
        prefetchQueueProblemNumber = problemNumber;
    } else if (prefetchQueueProblemNumber !== problemNumber) {
        prefetchedNextProblems.length = 0;
        prefetchQueueProblemNumber = problemNumber;
    }
    return true;
}

function getPrefetchExcludeProblemIds() {
    const ids = new Set();
    if (currentProblem?.id) {
        ids.add(Number(currentProblem.id));
    }
    prefetchedNextProblems.forEach((problem) => {
        if (problem?.id) {
            ids.add(Number(problem.id));
        }
    });
    return Array.from(ids).filter((id) => Number.isInteger(id) && id > 0);
}

async function prefetchNextProblemCandidate() {
    if (!canPrefetchNextProblems()) {
        return false;
    }

    const requestedSessionId = Number(currentSession.id);
    const requestedProblemNumber = Number(currentProblemNumber);
    const requestedFilter = activeSubjectiveBucketFilter;
    const excludeIds = getPrefetchExcludeProblemIds();
    const params = new URLSearchParams();
    if (excludeIds.length > 0) {
        params.set('exclude_problem_ids', excludeIds.join(','));
    }
    const query = params.toString() ? `?${params.toString()}` : '';
    const response = await fetch(
        `${API_BASE}/problems/${requestedSessionId}/${requestedProblemNumber}/next${query}`
    );

    if (response.status === 404) {
        return false;
    }
    if (!response.ok) {
        const message = await response.text();
        console.debug('Prefetch next problem failed:', response.status, message);
        return false;
    }

    const candidate = await response.json();
    if (
        !candidate ||
        Number(currentSession?.id) !== requestedSessionId ||
        Number(currentProblemNumber) !== requestedProblemNumber ||
        activeSubjectiveBucketFilter !== requestedFilter
    ) {
        return false;
    }

    if (
        (currentProblem && candidate.id === currentProblem.id) ||
        prefetchedNextProblems.some((problem) => problem.id === candidate.id)
    ) {
        return false;
    }

    prefetchedNextProblems.push(candidate);
    return true;
}

async function fillNextProblemPrefetchQueue() {
    if (prefetchQueueInFlight || !canPrefetchNextProblems()) {
        return;
    }
    prefetchQueueInFlight = true;
    try {
        while (prefetchedNextProblems.length < PREFETCH_QUEUE_TARGET) {
            const added = await prefetchNextProblemCandidate();
            if (!added) {
                break;
            }
        }
    } finally {
        prefetchQueueInFlight = false;
    }
}

function triggerNextProblemPrefetch() {
    void fillNextProblemPrefetchQueue();
}

function usePrefetchedNextProblemIfAvailable() {
    if (!canPrefetchNextProblems()) {
        return false;
    }

    while (prefetchedNextProblems.length > 0) {
        const candidate = prefetchedNextProblems.shift();
        if (!candidate) continue;
        if (currentProblem && candidate.id === currentProblem.id) continue;

        currentProblem = candidate;
        addToHistory(currentProblem);
        displayCurrentProblem();
        triggerNextProblemPrefetch();
        return true;
    }
    return false;
}

function cacheRegeneratedAnswer(problemId, data) {
    regeneratedAnswerCache.set(problemId, data);
    if (regeneratedAnswerCache.size > MAX_REGENERATED_ANSWER_CACHE) {
        const oldestKey = regeneratedAnswerCache.keys().next().value;
        regeneratedAnswerCache.delete(oldestKey);
    }
}

async function warnIfQuizGeneratorIsOutdated() {
    if (!quizGeneratorVersionStatusRequest) {
        quizGeneratorVersionStatusRequest = fetch(`${API_BASE}/problems/quizgenerator-version`)
            .then(async (response) => response.ok ? response.json() : null)
            .catch(() => null);
    }

    const status = await quizGeneratorVersionStatusRequest;
    if (!quizGeneratorUpdateWarningShown && status?.is_latest === false) {
        quizGeneratorUpdateWarningShown = true;
        showNotification(
            `This server is using QuizGenerator ${status.installed_version}, but ${status.latest_version} is available. Regenerated answers may differ from the current question generator until the server is updated.`
        );
    }
}

async function getRegeneratedAnswer(problemId) {
    if (!problemId) {
        throw new Error('No problem loaded');
    }

    if (regeneratedAnswerCache.has(problemId)) {
        return regeneratedAnswerCache.get(problemId);
    }

    if (regeneratedAnswerRequests.has(problemId)) {
        return regeneratedAnswerRequests.get(problemId);
    }

    const request = (async () => {
        await warnIfQuizGeneratorIsOutdated();
        const response = await fetch(`${API_BASE}/problems/${problemId}/regenerate-answer`);
        let payload = null;
        try {
            payload = await response.json();
        } catch (error) {
            payload = null;
        }

        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to load answer');
        }

        cacheRegeneratedAnswer(problemId, payload);
        return payload;
    })();

    regeneratedAnswerRequests.set(problemId, request);
    try {
        return await request;
    } finally {
        regeneratedAnswerRequests.delete(problemId);
    }
}

async function ensureExplanationLoaded(problemId) {
    if (!problemId) {
        return false;
    }

    if (explanationCache[problemId]) {
        return true;
    }

    try {
        const data = await getRegeneratedAnswer(problemId);
        if (data.explanation_html || data.explanation_markdown) {
            explanationCache[problemId] = {
                html: data.explanation_html || null,
                markdown: data.explanation_markdown || null
            };
            return true;
        }
    } catch (error) {
        console.error('Failed to load explanation:', error);
    }

    return false;
}

function invalidateRegeneratedAnswer(problemId) {
    if (!problemId) return;
    regeneratedAnswerCache.delete(problemId);
    regeneratedAnswerRequests.delete(problemId);
}

function startSessionRegenerationPrefetch() {
    if (!currentSession || !currentSession.id) {
        return;
    }

    if (regenerationSessionPrefetchStarted.has(currentSession.id)) {
        return;
    }
    regenerationSessionPrefetchStarted.add(currentSession.id);

    fetch(`${API_BASE}/problems/session/${currentSession.id}/prefetch-regeneration`, {
        method: 'POST'
    })
        .then((response) => response.json().catch(() => null))
        .then((payload) => {
            if (!payload) return;
            if (payload.status === 'started') {
                console.log(`Started regeneration prefetch for session ${currentSession.id} (${payload.total_qr_problems} QR-backed problems)`);
            } else if (payload.status === 'already_running') {
                console.log(`Regeneration prefetch already running for session ${currentSession.id}`);
            } else if (payload.status === 'no_qr_data') {
                console.log(`No QR-backed problems to prefetch for session ${currentSession.id}`);
            }
        })
        .catch((error) => {
            console.debug('Failed to start session regeneration prefetch:', error);
        });
}

// Initialize grading interface when section becomes active
function initializeGrading() {
    if (!currentSession) return;

    const requestedProblemNumber = Number(window.__requestedProblemNumber);
    window.__requestedProblemNumber = null;
    const preferredProblemNumber = Number.isSafeInteger(requestedProblemNumber) && requestedProblemNumber > 0
        ? requestedProblemNumber
        : null;

    lastSessionStats = null;
    startSessionRegenerationPrefetch();
    loadProblemMaxPoints();
    loadProblemNumbers(preferredProblemNumber);
    setupGradingControls();
    updateOverallProgress();
    setupProblemImageResize();
}

// Ensure global access for navigation hooks.
window.initializeGrading = initializeGrading;

// Load max points metadata for all problems
async function loadProblemMaxPoints() {
    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/problem-max-points-all`);
        const data = await response.json();
        problemMaxPoints = data.max_points || {};
        if (currentProblemNumber) updateMaxPointsDropdown();
    } catch (error) {
        console.error('Failed to load max points metadata:', error);
        problemMaxPoints = {};
    }
}

// Show notification overlay
function showNotification(message, callback) {
    const overlay = document.getElementById('notification-overlay');
    const messageEl = document.getElementById('notification-message');
    const okBtn = document.getElementById('notification-ok');

    messageEl.textContent = message;
    overlay.style.display = 'flex';

    const dismiss = () => {
        overlay.style.display = 'none';
        document.removeEventListener('keydown', handleNotificationKey);
        if (callback) callback();
    };

    const handleNotificationKey = (e) => {
        if (e.key === 'Enter') {
            e.preventDefault();
            dismiss();
        }
    };

    okBtn.onclick = dismiss;
    document.addEventListener('keydown', handleNotificationKey);

    // Focus the button for accessibility
    okBtn.focus();
}

function escapeHtml(value) {
    return String(value ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#39;');
}

function getStudentDisplayName(student) {
    return student.display_name
        || student.student_name
        || student.approximate_name
        || `Document ${student.document_id}`;
}

// Update max points dropdown based on current problem number
function updateMaxPointsDropdown() {
    const maxPointsInput = document.getElementById('max-points-input');
    const scoreInput = document.getElementById('score-input');
    const cachedMaxRaw = problemMaxPoints[currentProblemNumber];
    const cachedMax = Number(cachedMaxRaw);

    // Default to 8 if not set
    const maxPoints = Number.isNaN(cachedMax) ? 8 : cachedMax;

    maxPointsInput.value = maxPoints;
    scoreInput.max = maxPoints;
}

function getCurrentProblemMaxPoints() {
    const maxPointsInput = document.getElementById('max-points-input');
    const fromInput = parseFloat(maxPointsInput?.value || '');
    if (!Number.isNaN(fromInput) && fromInput >= 0 && fromInput <= 100) {
        return fromInput;
    }
    const fromCache = parseFloat(problemMaxPoints[currentProblemNumber]);
    if (!Number.isNaN(fromCache) && fromCache >= 0 && fromCache <= 100) {
        return fromCache;
    }
    return 8;
}

function updateProblemSelectUngradedCounts(problemStats = []) {
    const select = document.getElementById('problem-select');
    if (!select) return;

    const ungradedByProblem = {};
    if (Array.isArray(problemStats)) {
        problemStats.forEach((ps) => {
            const problemNumber = Number(ps.problem_number);
            if (Number.isNaN(problemNumber)) return;
            const numTotal = Number(ps.num_total || 0);
            const numGraded = Number(ps.num_graded || 0);
            ungradedByProblem[problemNumber] = Math.max(numTotal - numGraded, 0);
        });
    }

    [...select.options].forEach((option) => {
        const problemNumber = Number(option.value);
        if (Number.isNaN(problemNumber)) return;
        const ungradedCount = Number(ungradedByProblem[problemNumber] || 0);
        option.textContent = `Problem ${problemNumber} (${ungradedCount})`;
    });
}

function toNonNegativeNumber(value, fallback = 0) {
    const parsed = Number(value);
    if (Number.isNaN(parsed) || !Number.isFinite(parsed)) {
        return Math.max(0, Number(fallback) || 0);
    }
    return Math.max(0, parsed);
}

// Ungraded responses expected to need real grading: those the AI handwriting
// analysis has not judged blank.
function formatLikelyLeftToGrade(problem) {
    const likely = problem?.ungraded_likely_nonblank;
    if (likely === null || likely === undefined) return '';
    return ` · ~${likely} left to grade`;
}

function renderGradingProgressText() {
    if (!currentProblem) return;
    let progressText = `${currentProblem.current_index} / ${currentProblem.total_count}`;
    if (isGroupingMode(currentProblem.grading_mode)) {
        progressText = `${currentProblem.subjective_triaged_count} triaged / ${currentProblem.total_count}`;
        if (currentProblem.subjective_untriaged_count > 0) {
            const estimatedBlank = getEstimatedRemainingBlankCount();
            progressText += estimatedBlank > 0
                ? ` (${currentProblem.subjective_untriaged_count} remaining, est. blank ${estimatedBlank})`
                : ` (${currentProblem.subjective_untriaged_count} remaining)`;
        }
    } else if (currentProblem.ungraded_ai_blank > 0) {
        progressText += formatLikelyLeftToGrade(currentProblem);
        progressText += ` (${currentProblem.ungraded_ai_blank} AI blank)`;
    }
    const progressEl = document.getElementById('grading-progress');
    if (progressEl) progressEl.textContent = progressText;
}

// Local progress tally for the current problem number.
//
// Prefetched problems carry the counts from when they were fetched, which lag
// behind by however many grades happened since. Instead of trusting those, the
// tally is seeded from a problem loaded directly from the server and then
// updated locally as grades are submitted. Skip and Back change nothing.
let gradingTally = null;

const TALLY_FIELDS = ['current_index', 'total_count', 'ungraded_ai_blank', 'ungraded_likely_nonblank'];

function seedGradingTally(problem) {
    if (!problem || problem.graded || isGroupingMode(problem.grading_mode)) return;
    gradingTally = { problem_number: Number(problem.problem_number) };
    TALLY_FIELDS.forEach((field) => { gradingTally[field] = toNonNegativeNumber(problem[field], 0); });
}

function resetGradingTally() {
    gradingTally = null;
}

// Record a submitted grade for a response that was ungraded when shown.
function recordGradeInTally(problem) {
    if (!gradingTally || !problem || Number(problem.problem_number) !== gradingTally.problem_number) return;
    gradingTally.current_index = Math.min(gradingTally.current_index + 1, gradingTally.total_count + 1);
    if (problem.transcription_is_blank === true) {
        gradingTally.ungraded_ai_blank = Math.max(gradingTally.ungraded_ai_blank - 1, 0);
    } else {
        gradingTally.ungraded_likely_nonblank = Math.max(gradingTally.ungraded_likely_nonblank - 1, 0);
    }
}

// Overwrite a displayed ungraded problem's (possibly stale) counts from the tally.
function applyGradingTally(problem) {
    if (!gradingTally || !problem || problem.graded) return;
    if (Number(problem.problem_number) !== gradingTally.problem_number) return;
    TALLY_FIELDS.forEach((field) => { problem[field] = gradingTally[field]; });
}

function getEstimatedRemainingBlankCount() {
    if (!currentProblem || !isGroupingMode(currentProblem.grading_mode)) {
        return 0;
    }
    const remaining = toNonNegativeNumber(currentProblem.subjective_untriaged_count, 0);
    const ungradedBlank = toNonNegativeNumber(currentProblem.ungraded_blank, 0);
    return Math.min(remaining, ungradedBlank);
}

// Load available problem numbers
async function loadProblemNumbers(preferredProblemNumber = null) {
    try {
        const [numbersResponse, statsResponse] = await Promise.all([
            fetch(`${API_BASE}/sessions/${currentSession.id}/problem-numbers`),
            fetch(`${API_BASE}/sessions/${currentSession.id}/stats`)
        ]);

        if (!numbersResponse.ok) {
            const message = await numbersResponse.text();
            console.error('Failed to load problem numbers:', numbersResponse.status, message);
            return;
        }

        const data = await numbersResponse.json();
        let stats = { problem_stats: [] };
        if (statsResponse.ok) {
            stats = await statsResponse.json();
        } else {
            const message = await statsResponse.text();
            console.warn('Failed to load stats for problem counts:', statsResponse.status, message);
        }
        availableProblemNumbers = data.problem_numbers;

        const select = document.getElementById('problem-select');
        select.innerHTML = '';

        availableProblemNumbers.forEach(num => {
            const option = document.createElement('option');
            option.value = num;
            option.textContent = `Problem ${num} (0)`;
            select.appendChild(option);
        });
        updateProblemSelectUngradedCounts(stats.problem_stats);

        const requestedProblem = Number(preferredProblemNumber);
        currentProblemNumber = availableProblemNumbers.includes(requestedProblem)
            ? requestedProblem
            : availableProblemNumbers[0] || 1;
        activeSubjectiveBucketFilter = '';
        invalidateNextProblemPrefetch();
        select.value = currentProblemNumber;
        await loadSubjectiveSettings(currentProblemNumber, true);
        applyGradingModeUI();
        select.onchange = async () => {
            closeSubjectiveBucketDialog();
            currentProblemNumber = parseInt(select.value);
            activeSubjectiveBucketFilter = '';
            invalidateNextProblemPrefetch();
            await loadSubjectiveSettings(currentProblemNumber, true);
            applyGradingModeUI();
            updateMaxPointsDropdown();
            const progressPromise = updateOverallProgress(); // Update progress bar when changing problems
            await loadProblemOrMostRecent();
            await progressPromise;
        };

        // On entry, keep the requested question open.  Prefer an ungraded
        // response, but when the question is complete show its most recently
        // graded response instead of advancing through other questions or
        // redirecting to Statistics.
        await loadProblemOrMostRecent();
    } catch (error) {
        console.error('Failed to load problem numbers:', error);
    }
}

function renderOverallProgressFromStats(stats) {
    if (!stats) return;

    updateProblemSelectUngradedCounts(stats.problem_stats);
    const clampPercent = (value) => Math.max(0, Math.min(100, value));

    const percentage = clampPercent(stats.progress_percentage || 0);
    document.getElementById('overall-progress-label').textContent =
        `Overall: ${stats.problems_graded} / ${stats.total_problems} (${percentage.toFixed(1)}%)`;

    const sortedProblemStats = [...stats.problem_stats]
        .sort((a, b) => a.problem_number - b.problem_number);
    const segmentContainer = document.getElementById('overall-problem-segments');
    const dividerContainer = document.getElementById('overall-problem-dividers');
    const currentProblemWindow = document.getElementById('current-problem-window');
    const currentProblemWindowGraded = document.getElementById('current-problem-window-graded');
    const currentProblemWindowTriaged = document.getElementById('current-problem-window-triaged');
    const currentProblemWindowUngraded = document.getElementById('current-problem-window-ungraded');
    const currentProblemWindowBlank = document.getElementById('current-problem-window-blank');
    segmentContainer.innerHTML = '';
    if (dividerContainer) dividerContainer.innerHTML = '';

    if (stats.total_problems > 0) {
        let cumulativeTotal = 0;
        sortedProblemStats.forEach((ps) => {
            if (!ps || ps.num_total <= 0) {
                return;
            }

            const segmentLeftPercent = clampPercent((cumulativeTotal / stats.total_problems) * 100);
            const segmentWidthPercent = clampPercent((ps.num_total / stats.total_problems) * 100);
            const gradedCount = Math.min(Math.max(ps.num_graded || 0, 0), ps.num_total);
            const gradedPercentWithin = clampPercent((gradedCount / ps.num_total) * 100);

            const segment = document.createElement('div');
            segment.className = 'problem-progress-segment';
            segment.style.left = `${segmentLeftPercent}%`;
            segment.style.width = `${segmentWidthPercent}%`;

            const segmentFill = document.createElement('div');
            segmentFill.className = 'problem-progress-segment-fill';
            segmentFill.style.width = `${gradedPercentWithin}%`;
            segment.appendChild(segmentFill);

            // Show predicted blanks at the right end of every problem with ungraded
            // work. The current problem's window draws its own strip on top.
            if (ps.problem_number !== Number(currentProblemNumber)) {
                const remaining = Math.max(ps.num_total - gradedCount, 0);
                const predictedBlank = Math.min(
                    Math.max(ps.num_predicted_blank_remaining || 0, 0), remaining);
                if (predictedBlank > 0) {
                    const blankStrip = document.createElement('div');
                    blankStrip.className = 'problem-progress-segment-blank';
                    blankStrip.style.width = `${clampPercent((predictedBlank / ps.num_total) * 100)}%`;
                    segment.appendChild(blankStrip);
                }
            }

            segmentContainer.appendChild(segment);

            // Thin line between problems, drawn above all fills and the window.
            if (dividerContainer && cumulativeTotal > 0) {
                const divider = document.createElement('div');
                divider.className = 'problem-progress-divider';
                divider.style.left = `${segmentLeftPercent}%`;
                dividerContainer.appendChild(divider);
            }

            cumulativeTotal += ps.num_total;
        });
    }

    const clearCurrentProblemWindow = () => {
        currentProblemWindow.style.width = '0%';
        currentProblemWindow.style.left = '0%';
        currentProblemWindowGraded.style.width = '0%';
        if (currentProblemWindowTriaged) {
            currentProblemWindowTriaged.style.left = '0%';
            currentProblemWindowTriaged.style.width = '0%';
        }
        currentProblemWindowUngraded.style.width = '0%';
        currentProblemWindowBlank.style.width = '0%';
    };

    const currentProblemStats = sortedProblemStats.find(
        (p) => p.problem_number === Number(currentProblemNumber)
    );
    if (!currentProblemStats || stats.total_problems <= 0 || currentProblemStats.num_total <= 0) {
        clearCurrentProblemWindow();
        return;
    }

    // Current-problem window position uses total work distribution, not graded work.
    const totalBeforeCurrent = sortedProblemStats
        .filter((ps) => ps.problem_number < Number(currentProblemNumber))
        .reduce((sum, ps) => sum + ps.num_total, 0);
    const currentProblemStartPercent = clampPercent((totalBeforeCurrent / stats.total_problems) * 100);
    const currentProblemWidthPercent = clampPercent((currentProblemStats.num_total / stats.total_problems) * 100);

    const gradedCount = Math.min(
        Math.max(currentProblemStats.num_graded || 0, 0),
        currentProblemStats.num_total
    );
    const settings = subjectiveSettingsByProblem.get(Number(currentProblemNumber));
    const isGrouping = isGroupingMode(settings?.grading_mode);
    const triagedCount = isGrouping
        ? Math.min(
            toNonNegativeNumber(settings?.triaged_count, 0),
            Math.max(currentProblemStats.num_total - gradedCount, 0)
        )
        : 0;
    const untriagedCount = Math.max(currentProblemStats.num_total - gradedCount - triagedCount, 0);
    const blankUngradedCount = Math.min(
        Math.max(currentProblemStats.num_predicted_blank_remaining || 0, 0),
        untriagedCount
    );

    const gradedWithinCurrentPercent = clampPercent((gradedCount / currentProblemStats.num_total) * 100);
    const triagedWithinCurrentPercent = clampPercent((triagedCount / currentProblemStats.num_total) * 100);
    const ungradedWithinCurrentPercent = clampPercent((untriagedCount / currentProblemStats.num_total) * 100);
    const blankWithinCurrentPercent = clampPercent((blankUngradedCount / currentProblemStats.num_total) * 100);

    currentProblemWindow.style.left = `${currentProblemStartPercent}%`;
    currentProblemWindow.style.width = `${currentProblemWidthPercent}%`;
    currentProblemWindowGraded.style.width = `${gradedWithinCurrentPercent}%`;
    if (currentProblemWindowTriaged) {
        currentProblemWindowTriaged.style.left = `${gradedWithinCurrentPercent}%`;
        currentProblemWindowTriaged.style.width = `${triagedWithinCurrentPercent}%`;
    }
    currentProblemWindowUngraded.style.width = `${ungradedWithinCurrentPercent}%`;
    currentProblemWindowBlank.style.width = `${blankWithinCurrentPercent}%`;
}

function refreshOverallProgressFromCachedStats() {
    if (!lastSessionStats) return;
    renderOverallProgressFromStats(lastSessionStats);
}

// Update overall progress display
async function updateOverallProgress() {
    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/stats`);
        if (!response.ok) {
            const message = await response.text();
            console.error('Failed to load stats for progress:', response.status, message);
            return;
        }

        const stats = await response.json();
        lastSessionStats = stats;
        renderOverallProgressFromStats(stats);
    } catch (error) {
        console.error('Failed to update overall progress:', error);
    }
}

// Upload more exams button
document.getElementById('upload-more-btn').addEventListener('click', () => {
    if (!currentSession) return;
    // Navigate back to upload section with currentSession still set
    navigateToSection('upload-section');
    // Show a message that we're adding to existing session
    document.getElementById('initial-upload-message').style.display = 'block';
    document.getElementById('initial-upload-message').innerHTML =
        `<strong>Adding exams to:</strong> ${currentSession.assignment_name} - ${currentSession.course_name || `Course ${currentSession.course_id}`}`;
});


// Setup grading controls
function setupGradingControls() {
    document.getElementById('submit-grade-btn').onclick = submitGrade;
    document.getElementById('subjective-assign-btn').onclick = submitSubjectiveTriage;
    document.getElementById('subjective-clear-btn').onclick = clearSubjectiveTriage;
    document.getElementById('subjective-finalize-btn').onclick = openSubjectiveFinalizeDialog;
    document.getElementById('subjective-reopen-btn').onclick = () => submitSubjectiveReopen({ openFinalizeDialog: true });
    document.getElementById('clear-problem-grades-btn').onclick = clearGradesForCurrentProblem;
    document.getElementById('toggle-danger-actions-btn').onclick = () => {
        const panel = document.getElementById('danger-actions-panel');
        panel.style.display = panel.style.display === 'none' ? '' : 'none';
    };
    document.getElementById('regenerate-session-cache-btn').onclick = regenerateSessionAnswerCache;
    document.getElementById('next-problem-btn').onclick = loadNextProblem;
    document.getElementById('back-problem-btn').onclick = loadPreviousProblem;
    document.getElementById('view-stats-btn').onclick = () => {
        navigateToSection('stats-section');
        loadStatistics();
    };

    // Continue grading button (in stats section)
    document.getElementById('continue-grading-btn').onclick = () => {
        navigateToSection('grading-section');
    };

    // Max points input handler
    const maxPointsInput = document.getElementById('max-points-input');
    maxPointsInput.onchange = async (e) => {
        const maxPoints = parseFloat(e.target.value);
        if (Number.isNaN(maxPoints) || !currentProblemNumber) {
            return;
        }
        if (maxPoints < 0 || maxPoints > 100) {
            showNotification('Max points must be between 0 and 100.');
            updateMaxPointsDropdown();
            return;
        }

        // Update input max
        document.getElementById('score-input').max = maxPoints;

        // Save to cache
        problemMaxPoints[currentProblemNumber] = maxPoints;

        // Save to backend
        try {
            const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/problem-max-points?problem_number=${currentProblemNumber}&max_points=${maxPoints}`, {
                method: 'PUT'
            });

            if (!response.ok) {
                throw new Error('Failed to save max points');
            }

            // Update current problem object
            if (currentProblem) {
                currentProblem.max_points = maxPoints;
            }
        } catch (error) {
            console.error('Failed to save max points:', error);
            alert('Failed to save max points: ' + error.message);
        }
    };

    const gradingModeSelect = document.getElementById('grading-mode-select');
    gradingModeSelect.onchange = async (e) => {
        const requestedMode = String(e.target.value || '');
        const mode = ['subjective', 'tag'].includes(requestedMode) ? requestedMode : 'calculation';
        const settings = getCurrentSubjectiveSettings() || {
            problem_number: Number(currentProblemNumber),
            grading_mode: mode,
            buckets: cloneDefaultSubjectiveBuckets(),
            bucket_usage: {}
        };
        settings.grading_mode = mode;
        if (isGroupingMode(mode) && (!Array.isArray(settings.buckets) || settings.buckets.length === 0)) {
            settings.buckets = cloneDefaultSubjectiveBuckets();
        }
        if (mode !== 'subjective') {
            selectedSubjectiveBucketId = null;
        }
        if (mode !== 'tag') {
            selectedSubjectiveTagIds = new Set();
        }
        subjectiveBucketDraftByProblem.delete(Number(currentProblemNumber));
        closeSubjectiveBucketDialog();
        currentSubjectiveSettings = settings;
        subjectiveSettingsByProblem.set(Number(currentProblemNumber), settings);
        applyGradingModeUI();

        try {
            await saveSubjectiveSettings();
            await loadSubjectiveSettings(Number(currentProblemNumber), true);
            applyGradingModeUI();
            invalidateNextProblemPrefetch();
            await loadProblemOrMostRecent();
        } catch (error) {
            console.error('Failed to save grading mode:', error);
            alert(error.message || 'Failed to save grading mode');
            await loadSubjectiveSettings(Number(currentProblemNumber), true);
            applyGradingModeUI();
        }
    };

    const manageBucketsBtn = document.getElementById('subjective-manage-buckets-btn');
    if (manageBucketsBtn) {
        manageBucketsBtn.onclick = () => {
            openSubjectiveBucketDialog();
        };
    }

    document.getElementById('subjective-add-bucket-btn').onclick = () => {
        const settings = getCurrentSubjectiveSettings();
        if (!settings) return;
        const problemNumber = Number(currentProblemNumber);
        const draft = subjectiveBucketDraftByProblem.get(problemNumber) || buildBucketDraftFromSettings(problemNumber);
        const nextIndex = draft.length + 1;
        const newBucketId = `bucket_${Date.now()}_${nextIndex}`;
        const isTag = isTagMode(settings.grading_mode);
        draft.push({
            id: newBucketId,
            label: `${isTag ? 'Tag' : 'Bucket'} ${nextIndex}`,
            color: bucketColorFromSeed(newBucketId)
        });
        subjectiveBucketDraftByProblem.set(problemNumber, draft);
        renderSubjectiveBucketEditor();
    };
    document.getElementById('subjective-reset-default-buckets-btn').onclick = () => {
        const settings = getCurrentSubjectiveSettings();
        if (!settings) return;
        const noun = isTagMode(settings.grading_mode) ? 'tags' : 'buckets';
        const confirmed = confirm(
            `Reset ${noun} to defaults?\n\n` +
            `This will replace your current unsaved ${noun} in this editor.`
        );
        if (!confirmed) return;
        buildDefaultBucketDraft(Number(currentProblemNumber));
        renderSubjectiveBucketEditor();
    };
    document.getElementById('subjective-clear-buckets-btn').onclick = () => {
        const settings = getCurrentSubjectiveSettings();
        if (!settings) return;
        const noun = isTagMode(settings.grading_mode) ? 'tags' : 'buckets';
        const confirmed = confirm(
            `Clear all ${noun} from this draft?\n\n` +
            `You can add new ones after clearing.`
        );
        if (!confirmed) return;
        subjectiveBucketDraftByProblem.set(Number(currentProblemNumber), []);
        renderSubjectiveBucketEditor();
    };

    document.getElementById('subjective-save-settings-btn').onclick = async () => {
        try {
            await saveSubjectiveSettings();
            closeSubjectiveBucketDialog();
            renderSubjectiveBucketFilter();
            renderSubjectiveBucketHistogram();
            showNotification('Subjective bucket settings saved.');
        } catch (error) {
            console.error('Failed to save subjective settings:', error);
            alert(error.message || 'Failed to save subjective settings');
        }
    };

    const subjectiveBucketCancelBtn = document.getElementById('subjective-bucket-cancel-btn');
    if (subjectiveBucketCancelBtn) {
        subjectiveBucketCancelBtn.onclick = () => closeSubjectiveBucketDialog();
    }
    const blankReviewDialogEl = document.getElementById('blank-review-dialog');
    if (blankReviewDialogEl && blankReviewDialogEl.style.display === 'flex') {
        return;
    }

    const subjectiveBucketDialog = document.getElementById('subjective-bucket-dialog');
    if (subjectiveBucketDialog) {
        subjectiveBucketDialog.onclick = (event) => {
            if (event.target === subjectiveBucketDialog) {
                closeSubjectiveBucketDialog();
            }
        };
    }

    const subjectiveFilterSelect = document.getElementById('subjective-view-filter');
    if (subjectiveFilterSelect) {
        subjectiveFilterSelect.onchange = async (e) => {
            activeSubjectiveBucketFilter = e.target.value || '';
            invalidateNextProblemPrefetch();
            if (!activeSubjectiveBucketFilter) {
                await loadProblemOrMostRecent();
                return;
            }
            try {
                await loadProblemFromActiveBucketFilter('next', true);
            } catch (error) {
                console.error('Failed to apply bucket filter:', error);
                alert('Failed to load filtered responses: ' + error.message);
            }
        };
    }

    document.getElementById('subjective-finalize-cancel-btn').onclick = closeSubjectiveFinalizeDialog;
    document.getElementById('subjective-finalize-confirm-btn').onclick = submitSubjectiveFinalize;

    // Keyboard shortcuts
    if (!gradingKeyboardShortcutsBound) {
        document.addEventListener('keydown', handleGradingKeyboard);
        gradingKeyboardShortcutsBound = true;
    }
}

// Handle keyboard shortcuts for grading
function handleGradingKeyboard(e) {
    // Only handle when grading section is active
    if (!document.getElementById('grading-section').classList.contains('active')) {
        return;
    }

    // Don't handle if notification overlay is visible
    const notificationOverlay = document.getElementById('notification-overlay');
    if (notificationOverlay && notificationOverlay.style.display === 'flex') {
        return;
    }

    // Don't handle if default feedback dialog is open
    const defaultFeedbackDialog = document.getElementById('edit-default-feedback-dialog');
    if (defaultFeedbackDialog && defaultFeedbackDialog.style.display === 'flex') {
        return;
    }

    // Don't handle if add tag dialog is open
    const addTagDialog = document.getElementById('add-tag-dialog');
    if (addTagDialog && addTagDialog.style.display === 'flex') {
        return;
    }

    const manualQrDialog = document.getElementById('manual-qr-dialog');
    if (manualQrDialog && manualQrDialog.style.display === 'flex') {
        return;
    }

    const subjectiveFinalizeDialog = document.getElementById('subjective-finalize-dialog');
    if (subjectiveFinalizeDialog && subjectiveFinalizeDialog.style.display === 'flex') {
        return;
    }

    const subjectiveBucketDialog = document.getElementById('subjective-bucket-dialog');
    if (subjectiveBucketDialog && subjectiveBucketDialog.style.display === 'flex') {
        return;
    }

    // Don't handle if typing in textarea
    if (e.target.tagName === 'TEXTAREA') {
        return;
    }

    // Enter key - submit and move to next
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        const groupingMode = getCurrentSubjectiveSettings()?.grading_mode;
        if (isGroupingMode(groupingMode)) {
            if (isTagMode(groupingMode) && selectedSubjectiveTagIds.size === 0) {
                if (shouldUseSubjectiveBucketFilter()) {
                    void loadProblemFromActiveBucketFilter('next', false);
                } else {
                    void loadNextProblem({
                        excludeProblemIds: currentProblem?.id ? [currentProblem.id] : []
                    });
                }
                return;
            }
            void submitSubjectiveTriage();
        } else {
            void submitGrade();
        }
    }

    // Number keys 0-9 or dash (-) - quick score entry (but not when typing in other inputs)
    // Also ignore if any modifier keys are pressed (Cmd/Ctrl/Alt for browser shortcuts like zoom)
    if ((/^[0-9]$/.test(e.key) || e.key === '-') &&
        !e.metaKey && !e.ctrlKey && !e.altKey && // Ignore if modifier keys are held
        e.target.tagName !== 'INPUT' &&
        e.target.tagName !== 'SELECT' &&
        e.target.tagName !== 'TEXTAREA' &&
        !e.target.isContentEditable &&
        e.target.id !== 'score-input' &&
        e.target.id !== 'feedback-input' &&
        e.target.id !== 'max-points-input') {
        e.preventDefault();
        document.getElementById('score-input').value = e.key;
        document.getElementById('score-input').focus();
    }
}

function autoSizeProblemContainerToImage(problemImage) {
    const scrollContainer = document.getElementById('problem-scroll-container');
    if (!scrollContainer || !problemImage) return;

    const displayedHeight = problemImage.offsetHeight;
    if (!displayedHeight || displayedHeight <= 0) return;

    const fullImageHeight = Math.ceil(displayedHeight + 40); // include borders/padding breathing room
    scrollContainer.dataset.maxImageHeight = String(fullImageHeight);
    scrollContainer.style.height = `${fullImageHeight}px`;
}

// Display the current problem (common display logic)
function displayCurrentProblem() {
    if (!currentProblem) return;

    // Only problem number (rather than the individual submission) belongs in
    // the URL.  Moving through submissions for one question therefore does
    // not flood browser history, while changing questions remains bookmarkable.
    if (document.getElementById('grading-section').classList.contains('active')) {
        updateRouteForProblem();
    }

    clearStaleHandwritingBatchStatus();

    // Display problem
    const problemImage = document.getElementById('problem-image');
    problemImage.onload = () => {
        autoSizeProblemContainerToImage(problemImage);
    };
    problemImage.src = `data:image/png;base64,${currentProblem.image_data}`;
    if (problemImage.complete && problemImage.naturalHeight > 0) {
        requestAnimationFrame(() => autoSizeProblemContainerToImage(problemImage));
    }

    const settings = getCurrentSubjectiveSettings();
    if (settings) {
        settings.grading_mode = normalizeGradingMode(currentProblem.grading_mode || settings.grading_mode || 'calculation');
        if (isGroupingMode(settings.grading_mode)) {
            // Keep local subjective counters authoritative to avoid regressions from
            // stale prefetched payloads.
            const triagedCount = toNonNegativeNumber(
                settings.triaged_count,
                currentProblem.subjective_triaged_count || 0
            );
            const untriagedCount = toNonNegativeNumber(
                settings.untriaged_count,
                currentProblem.subjective_untriaged_count || 0
            );
            settings.triaged_count = triagedCount;
            settings.untriaged_count = untriagedCount;
            currentProblem.subjective_triaged_count = triagedCount;
            currentProblem.subjective_untriaged_count = untriagedCount;
        } else {
            settings.triaged_count = 0;
            settings.untriaged_count = 0;
        }
        settings.total_count = currentProblem.total_count || settings.total_count || 0;
        subjectiveSettingsByProblem.set(Number(currentProblemNumber), settings);
        currentSubjectiveSettings = settings;
    }
    if (isTagMode(normalizeGradingMode(currentProblem.grading_mode))) {
        selectedSubjectiveTagIds = new Set(
            parseTagSignature(currentProblem.subjective_bucket_id || '')
        );
        selectedSubjectiveBucketId = null;
    } else {
        selectedSubjectiveBucketId = currentProblem.subjective_bucket_id || null;
        selectedSubjectiveTagIds = new Set();
    }
    const subjectiveNotesInput = document.getElementById('subjective-notes-input');
    if (subjectiveNotesInput) {
        subjectiveNotesInput.value = currentProblem.subjective_notes || '';
    }

    applyGradingTally(currentProblem);
    renderGradingProgressText();
    applyGradingModeUI();
    refreshOverallProgressFromCachedStats();

    // Update max points from cache
    updateMaxPointsDropdown();

    // Show/hide "Show Answer" button based on QR data availability
    const showAnswerBtn = document.getElementById('show-answer-btn');
    if (currentProblem.has_qr_data) {
        showAnswerBtn.style.display = 'inline-block';
    } else {
        showAnswerBtn.style.display = 'none';
    }

    // Update answer dialog if it's currently visible
    const answerDialog = document.getElementById('answer-dialog');
    if (answerDialog && answerDialog.style.display === 'flex') {
        updateAnswerDialog();
    }

    // Update transcription dialog if it's currently visible
    const transcriptionDialog = document.getElementById('transcription-dialog');
    if (transcriptionDialog && transcriptionDialog.style.display === 'flex') {
        updateTranscriptionDialog();
    }

    // Populate form based on whether it's graded or blank
    if (currentProblem.graded) {
        // Already graded - show existing grade
        document.getElementById('score-input').value = currentProblem.score != null ? currentProblem.score : '';
        document.getElementById('feedback-input').value = currentProblem.response_specific_feedback || '';

        // Remove blank indicator
        const oldBlankIndicator = document.getElementById('blank-indicator');
        if (oldBlankIndicator) oldBlankIndicator.remove();

        // Remove AI indicator
        const oldAiIndicator = document.getElementById('ai-graded-indicator');
        if (oldAiIndicator) oldAiIndicator.remove();
    } else if (currentProblem.score != null && !currentProblem.graded) {
        // AI-graded suggestion takes priority over the blank indicator
        document.getElementById('score-input').value = currentProblem.score != null ? currentProblem.score : '';
        document.getElementById('feedback-input').value = currentProblem.response_specific_feedback || '';

        // Remove blank indicator
        const oldBlankIndicator = document.getElementById('blank-indicator');
        if (oldBlankIndicator) oldBlankIndicator.remove();

        // Show AI-graded indicator
        const aiIndicator = document.createElement('div');
        aiIndicator.id = 'ai-graded-indicator';
        aiIndicator.style.cssText = `
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
            box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3);
        `;
        aiIndicator.innerHTML = `
            <strong>🤖 AI-Graded (Needs Review)</strong>
            <div style="font-size: 12px; margin-top: 5px; opacity: 0.9;">
                Review and modify the score and feedback as needed, then submit
            </div>
        `;

        const oldAiIndicator = document.getElementById('ai-graded-indicator');
        if (oldAiIndicator) oldAiIndicator.remove();

        const indicatorContainer = document.getElementById('grading-indicators');
        if (indicatorContainer) {
            indicatorContainer.appendChild(aiIndicator);
        }
    } else if (currentProblem.transcription_is_blank === true) {
        // AI handwriting analysis judged this blank. Keep the score empty so the
        // grader decides whether to enter a score or type '-' for a blank.
        document.getElementById('score-input').value = '';
        document.getElementById('feedback-input').value =
            currentProblem.response_specific_feedback || '';

        // Show blank detection indicator
        const blankIndicator = document.createElement('div');
        blankIndicator.id = 'blank-indicator';
        blankIndicator.className = 'blank-indicator';
        blankIndicator.innerHTML = `
            <strong>⚠️ Blank Detected</strong>
            <div style="font-size: 12px; margin-top: 5px;">
                AI handwriting analysis judged this response blank
            </div>
        `;

        // Remove old indicator if exists
        const oldIndicator = document.getElementById('blank-indicator');
        if (oldIndicator) oldIndicator.remove();

        // Insert in the grading indicators area
        const indicatorContainer = document.getElementById('grading-indicators');
        if (indicatorContainer) {
            indicatorContainer.appendChild(blankIndicator);
        }
    } else {
        // Remove blank indicator if it exists
        const oldBlankIndicator = document.getElementById('blank-indicator');
        if (oldBlankIndicator) oldBlankIndicator.remove();

        // Clear form for non-AI-graded problems
        document.getElementById('score-input').value = '';
        document.getElementById('feedback-input').value = '';

        // Remove AI indicator if it exists
        const oldAiIndicator = document.getElementById('ai-graded-indicator');
        if (oldAiIndicator) oldAiIndicator.remove();
    }

    renderHandwritingAnalysisIndicator();

    // Load feedback tags and default feedback for this problem number
    if (currentSession && currentProblemNumber) {
        loadFeedbackTags(currentSession.id, currentProblemNumber);
        loadDefaultFeedback(currentSession.id, currentProblemNumber);
    }

    // Set explanation UI state (avoid eager regeneration fetch on every navigation)
    loadExplanation({ eager: false });
    if (document.getElementById('explanation-dialog')?.style.display === 'flex') {
        void showExplanationDialog();
    }
}

function renderHandwritingAnalysisIndicator() {
    const existing = document.getElementById('handwriting-analysis-indicator');
    if (existing) existing.remove();

    const analysisAvailable = [
        currentProblem.transcription_is_blank,
        currentProblem.transcription_is_relevant,
    ].some((value) => value !== null && value !== undefined);
    if (!analysisAvailable) return;

    const badges = [];
    if (currentProblem.transcription_is_blank === true) {
        badges.push('<span style="background:#4b5563;color:white;padding:3px 7px;border-radius:999px;">AI handwriting: blank</span>');
    } else if (currentProblem.transcription_is_relevant === false) {
        badges.push('<span style="background:#7f1d1d;color:white;padding:3px 7px;border-radius:999px;">AI handwriting: irrelevant</span>');
    } else if (currentProblem.transcription_is_relevant === true) {
        badges.push('<span style="background:#166534;color:white;padding:3px 7px;border-radius:999px;">AI handwriting: relevant</span>');
    }

    const indicator = document.createElement('div');
    indicator.id = 'handwriting-analysis-indicator';
    indicator.style.cssText = 'background:#eff6ff;border:1px solid #93c5fd;border-radius:8px;padding:10px 12px;font-size:13px;color:#1e3a8a;';
    indicator.innerHTML = `
        <strong>✍️ Handwriting analysis</strong>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:7px;">${badges.join('')}</div>
    `;

    const indicatorContainer = document.getElementById('grading-indicators');
    if (indicatorContainer) indicatorContainer.appendChild(indicator);
}

// Load problem for current problem number (ungraded if available, otherwise most recent)
async function loadProblemOrMostRecent() {
    try {
        if (shouldUseSubjectiveBucketFilter()) {
            const loaded = await loadProblemFromActiveBucketFilter('next', true);
            if (loaded) return;
        }

        // Try to load next ungraded problem first
        const nextResponse = await fetch(
            `${API_BASE}/problems/${currentSession.id}/${currentProblemNumber}/next`
        );

        if (nextResponse.ok) {
            // Found an ungraded problem, load it directly
            currentProblem = await nextResponse.json();
            seedGradingTally(currentProblem);
            await loadSubjectiveSettings(currentProblemNumber);
            addToHistory(currentProblem);
            displayCurrentProblem();
            triggerNextProblemPrefetch();
        } else if (nextResponse.status === 404) {
            // No ungraded problems, load most recently graded
            const prevResponse = await fetch(
                `${API_BASE}/problems/${currentSession.id}/${currentProblemNumber}/previous`
            );

            if (prevResponse.ok) {
                currentProblem = await prevResponse.json();
                await loadSubjectiveSettings(currentProblemNumber);
                addToHistory(currentProblem);
                displayCurrentProblem();
                triggerNextProblemPrefetch();
            } else {
                alert('No problems found for this problem number');
            }
        }
    } catch (error) {
        console.error('Failed to load problem:', error);
        alert('Failed to load problem: ' + error.message);
    }
}

function shouldUseSubjectiveBucketFilter() {
    const settings = getCurrentSubjectiveSettings();
    return Boolean(
        settings &&
        isGroupingMode(settings.grading_mode) &&
        activeSubjectiveBucketFilter
    );
}

async function loadProblemFromActiveBucketFilter(direction = 'next', reset = false) {
    if (!currentSession || !currentProblemNumber || !activeSubjectiveBucketFilter) return false;
    invalidateNextProblemPrefetch();

    const endpoint = direction === 'previous' ? 'previous' : 'next';
    const params = new URLSearchParams();
    if (!reset && currentProblem?.id) {
        params.set('current_problem_id', String(currentProblem.id));
    }
    const query = params.toString() ? `?${params.toString()}` : '';
    const url = `${API_BASE}/problems/${currentSession.id}/${currentProblemNumber}/bucket/${encodeURIComponent(activeSubjectiveBucketFilter)}/${endpoint}${query}`;

    const response = await fetch(url);
    if (response.status === 404) {
        const settings = getCurrentSubjectiveSettings();
        const filterLabel = isTagMode(settings?.grading_mode)
            ? formatTagSignatureLabel(activeSubjectiveBucketFilter, settings)
            : activeSubjectiveBucketFilter;
        showNotification(`No responses found in filter "${filterLabel}" for this problem.`);
        return false;
    }
    if (!response.ok) {
        const text = await response.text();
        throw new Error(text || 'Failed to load bucket-filtered response');
    }

    currentProblem = await response.json();
    await loadSubjectiveSettings(currentProblemNumber);
    addToHistory(currentProblem);
    displayCurrentProblem();
    return true;
}

// Add problem to history
function addToHistory(problem) {
    // If we're in the middle of history, remove everything after current position
    if (historyIndex < problemHistory.length - 1) {
        problemHistory = problemHistory.slice(0, historyIndex + 1);
    }

    // Add new problem to history
    problemHistory.push(problem);
    historyIndex = problemHistory.length - 1;

    // Limit history to last 50 problems to avoid memory issues
    if (problemHistory.length > 50) {
        problemHistory.shift();
        historyIndex--;
    }
}

// Load previous problem from history
async function loadPreviousProblem() {
    if (shouldUseSubjectiveBucketFilter()) {
        try {
            await loadProblemFromActiveBucketFilter('previous', false);
        } catch (error) {
            console.error('Failed to load previous bucket-filtered problem:', error);
            alert('Failed to load previous problem: ' + error.message);
        }
        return;
    }

    if (historyIndex > 0) {
        // Go back in history
        historyIndex--;
        const cachedProblem = problemHistory[historyIndex];
        currentProblem = cachedProblem;
        const targetHistoryIndex = historyIndex;
        const targetProblemId = cachedProblem?.id;
        const targetProblemNumber = cachedProblem?.problem_number;

        // Render immediately from local history so Back feels instant even on high latency links.
        if (targetProblemNumber) {
            currentProblemNumber = targetProblemNumber;
            document.getElementById('problem-select').value = currentProblemNumber;
            const cachedSettings = subjectiveSettingsByProblem.get(Number(currentProblemNumber));
            if (cachedSettings) {
                currentSubjectiveSettings = cachedSettings;
            }
            applyGradingModeUI();
        }
        displayCurrentProblem();

        // Refresh in background so history snapshots still converge to latest saved state.
        // Guard against race: only apply if user is still on the same history entry.
        if (targetProblemId) {
            try {
                const freshResponse = await fetch(`${API_BASE}/problems/${targetProblemId}`);
                if (freshResponse.ok) {
                    const freshProblem = await freshResponse.json();
                    if (historyIndex === targetHistoryIndex && currentProblem?.id === targetProblemId) {
                        problemHistory[targetHistoryIndex] = freshProblem;
                        currentProblem = freshProblem;
                        if (freshProblem.problem_number) {
                            currentProblemNumber = freshProblem.problem_number;
                            document.getElementById('problem-select').value = currentProblemNumber;
                            await loadSubjectiveSettings(currentProblemNumber);
                            applyGradingModeUI();
                        }
                        displayCurrentProblem();
                    }
                }
            } catch (error) {
                console.warn('Failed to refresh historical problem state, using cached snapshot:', error);
            }
        }
    } else {
        alert('No more previous problems in history');
    }
}

// Find next problem number with ungraded submissions
async function findNextUngradedProblem() {
    // Check each problem number to see if it has ungraded submissions
    for (const problemNum of availableProblemNumbers) {
        try {
            const response = await fetch(
                `${API_BASE}/problems/${currentSession.id}/${problemNum}/next`
            );
            if (response.ok) {
                return problemNum; // Found an ungraded problem
            }
        } catch (error) {
            console.error(`Error checking problem ${problemNum}:`, error);
        }
    }
    return null; // No ungraded problems found
}

async function maybeOfferSubjectiveFinalizeForCurrentProblem() {
    const settings = await loadSubjectiveSettings(Number(currentProblemNumber), true);
    if (!settings || !isGroupingMode(settings.grading_mode)) {
        return false;
    }

    const untriagedCount = Number(settings.untriaged_count || 0);
    const triagedCount = Number(settings.triaged_count || 0);
    const canFinalizeNow = untriagedCount === 0 && triagedCount > 0;
    if (!canFinalizeNow) {
        return false;
    }

    applyGradingModeUI();
    const shouldFinalizeNow = confirm(
        `All responses for Problem ${currentProblemNumber} are ${isTagMode(settings.grading_mode) ? 'tagged' : 'bucketed'}.\n\n` +
        `Finalize ${isTagMode(settings.grading_mode) ? 'tag' : 'subjective'} scores now?`
    );
    if (shouldFinalizeNow) {
        await openSubjectiveFinalizeDialog();
        return true;
    }
    return false;
}

// Load next ungraded problem
async function loadNextProblem(options = {}) {
    try {
        const excludeProblemIds = Array.isArray(options.excludeProblemIds)
            ? options.excludeProblemIds
                .map((id) => Number(id))
                .filter((id) => Number.isInteger(id) && id > 0)
            : [];

        if (shouldUseSubjectiveBucketFilter()) {
            await loadProblemFromActiveBucketFilter('next', false);
            return;
        }

        if (excludeProblemIds.length === 0 && usePrefetchedNextProblemIfAvailable()) {
            return;
        }

        const params = new URLSearchParams();
        if (excludeProblemIds.length > 0) {
            params.set('exclude_problem_ids', excludeProblemIds.join(','));
        }
        const query = params.toString() ? `?${params.toString()}` : '';
        const response = await fetch(
            `${API_BASE}/problems/${currentSession.id}/${currentProblemNumber}/next${query}`
        );

        if (response.status === 404) {
            const finalizeHandled = await maybeOfferSubjectiveFinalizeForCurrentProblem();
            if (finalizeHandled) {
                return;
            }

            // No more problems for this number
            // Find next ungraded problem number across all problems
            const nextUngradedProblem = await findNextUngradedProblem();

            if (nextUngradedProblem !== null) {
                // Found ungraded problems in another problem number
                if (lastGradedProblemNumber === currentProblemNumber) {
                    // Show notification if we just graded something
                    lastGradedProblemNumber = null;
                    showNotification(`All submissions for Problem ${currentProblemNumber} are graded! Moving to Problem ${nextUngradedProblem}...`, async () => {
                        invalidateNextProblemPrefetch();
                        currentProblemNumber = nextUngradedProblem;
                        document.getElementById('problem-select').value = currentProblemNumber;
                        await loadSubjectiveSettings(currentProblemNumber, true);
                        applyGradingModeUI();
                        updateMaxPointsDropdown();
                        loadNextProblem();
                    });
                } else {
                    // Silently move to next ungraded problem
                    invalidateNextProblemPrefetch();
                    currentProblemNumber = nextUngradedProblem;
                    document.getElementById('problem-select').value = currentProblemNumber;
                    await loadSubjectiveSettings(currentProblemNumber, true);
                    applyGradingModeUI();
                    updateMaxPointsDropdown();
                    loadNextProblem();
                }
            } else {
                // No more /next items available anywhere. This can mean either:
                // 1) fully graded, or 2) subjective-triaged but not finalized.
                let stats = null;
                try {
                    const statsResponse = await fetch(`${API_BASE}/sessions/${currentSession.id}/stats`);
                    if (statsResponse.ok) {
                        stats = await statsResponse.json();
                    }
                } catch (_error) {
                    stats = null;
                }

                const fullyGraded = stats && stats.problems_graded >= stats.total_problems;
                if (fullyGraded) {
                    if (lastGradedProblemNumber === currentProblemNumber) {
                        lastGradedProblemNumber = null;
                        showNotification('All problems are graded! 🎉', () => {
                            navigateToSection('stats-section');
                            loadStatistics();
                        });
                    } else {
                        navigateToSection('stats-section');
                        loadStatistics();
                    }
                } else {
                    showNotification('No untriaged/ungraded responses remain in this pass. Subjective problems may still need final score assignment.');
                }
            }
            return;
        }

        currentProblem = await response.json();
        // Fetched directly (not from the prefetch queue), so its counts are current.
        seedGradingTally(currentProblem);
        await loadSubjectiveSettings(currentProblemNumber);

        // Add to history and display
        addToHistory(currentProblem);
        displayCurrentProblem();
        triggerNextProblemPrefetch();

    } catch (error) {
        console.error('Failed to load problem:', error);
        alert('Failed to load problem');
    }
}

async function clearGradesForCurrentProblem() {
    if (!currentSession || currentProblemNumber === null || currentProblemNumber === undefined) return;

    const problemLabel = `problem ${currentProblemNumber}`;
    const confirmed = confirm(
        `Remove every submitted grade for ${problemLabel}?\n\n` +
        'This clears scores, feedback, manual/AI blank grades, and AI grading reasoning for all submissions of this problem. Handwriting analysis and grouping assignments are kept. This cannot be undone.'
    );
    if (!confirmed) return;

    const button = document.getElementById('clear-problem-grades-btn');
    const originalText = button.textContent;
    button.disabled = true;
    button.textContent = 'Removing Grades…';

    try {
        const response = await fetch(
            `${API_BASE}/sessions/${currentSession.id}/problems/${currentProblemNumber}/clear-grades`,
            { method: 'POST' }
        );
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) {
            throw new Error(payload.detail || 'Unable to remove grades');
        }

        invalidateNextProblemPrefetch();
        lastGradedProblemNumber = null;
        await updateOverallProgress();
        await loadNextProblem({ reset: true });
        showNotification(
            `Removed grades from ${payload.cleared_count} submission${payload.cleared_count === 1 ? '' : 's'} for ${problemLabel}.`
        );
    } catch (error) {
        console.error('Failed to remove grades for problem:', error);
        alert(`Failed to remove grades: ${error.message}`);
    } finally {
        button.disabled = false;
        button.textContent = originalText;
    }
}

async function regenerateSessionAnswerCache() {
    if (!currentSession) return;
    if (!confirm('Regenerate answer cache for every QR-backed problem in this session?\n\nThis discards cached answers and explanations, then rebuilds them in the background.')) {
        return;
    }
    const button = document.getElementById('regenerate-session-cache-btn');
    const originalText = button.textContent;
    button.disabled = true;
    button.textContent = 'Regenerating…';
    try {
        const response = await fetch(
            `${API_BASE}/problems/session/${currentSession.id}/regenerate-cache`,
            { method: 'POST' });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || 'Unable to regenerate answer cache');
        regeneratedAnswerCache.clear();
        explanationCache = {};
        showNotification(payload.status === 'no_qr_data'
            ? 'This session has no QR-backed answers to regenerate.'
            : 'Answer cache cleared; regeneration is running in the background.');
    } catch (error) {
        alert(`Failed to regenerate answer cache: ${error.message}`);
    } finally {
        button.disabled = false;
        button.textContent = originalText;
    }
}

// Submit grade for current problem
async function submitGrade() {
    if (!currentProblem) return;

    // Auto-apply selected tags before submitting
    if (typeof applySelectedTags === 'function' && selectedTagIds && selectedTagIds.size > 0) {
        await applySelectedTags();
    }

    const scoreValue = document.getElementById('score-input').value.trim();
    const maxPoints = problemMaxPoints[currentProblemNumber] || 8;

    // Check if it's a dash (for blank marking) or a number
    let score;
    let isBlank = false;
    if (scoreValue === '-') {
        score = '-';  // Send dash as-is to backend
        isBlank = true;
    } else {
        score = parseFloat(scoreValue);
        if (isNaN(score)) {
            alert('Please enter a valid score or "-" to mark as blank');
            return;
        }
        if (score > maxPoints) {
            alert(`Score cannot exceed ${maxPoints} points`);
            return;
        }
    }

    // Auto-apply default feedback if conditions are met
    if (typeof shouldApplyDefaultFeedback === 'function' && shouldApplyDefaultFeedback(score === '-' ? 0 : score, isBlank)) {
        applyDefaultFeedbackToTextarea();
    }

    let feedback = document.getElementById('feedback-input').value;

    // Auto-include explanation if checkbox is enabled.
    const includeExplanation = document.getElementById('include-explanation-checkbox');
    if (includeExplanation && includeExplanation.checked && currentProblem) {
        if (!explanationCache[currentProblem.id]) {
            await ensureExplanationLoaded(currentProblem.id);
        }
    }
    if (includeExplanation && includeExplanation.checked && currentProblem && explanationCache[currentProblem.id]) {
        const cachedExplanation = explanationCache[currentProblem.id];
        const explanationText = cachedExplanation.markdown || cachedExplanation.html || '';
        const explanationWithDisclaimer = 'Note: The explanation below is automatically generated and might not be correct.\n\n' + explanationText;

        if (explanationText && feedback.trim()) {
            // Append explanation with separator if there's existing feedback
            feedback = feedback + '\n\n---\n\n' + explanationWithDisclaimer;
        } else if (explanationText) {
            // Use explanation alone if no custom feedback
            feedback = explanationWithDisclaimer;
        }
    }

    // Show loading state
    const submitBtn = document.getElementById('submit-grade-btn');
    const originalText = submitBtn.textContent;
    submitBtn.disabled = true;
    submitBtn.textContent = 'Submitting...';

    const gradedProblem = currentProblem;
    try {
        const response = await fetch(`${API_BASE}/problems/${gradedProblem.id}/grade`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ score, feedback })
        });

        if (!response.ok) {
            throw new Error(`Failed to submit grade: ${response.statusText}`);
        }

        // Mark that we just graded this problem number
        lastGradedProblemNumber = currentProblemNumber;
        if (!gradedProblem.graded) {
            recordGradeInTally(gradedProblem);
        }

        // Load next problem first so navigation feels responsive on slower links.
        const progressPromise = updateOverallProgress();
        await loadNextProblem();
        await progressPromise;

        // Restore button state after loading next problem
        submitBtn.disabled = false;
        submitBtn.textContent = originalText;
    } catch (error) {
        console.error('Failed to submit grade:', error);
        alert('Failed to submit grade: ' + error.message);

        // Restore button state on error
        submitBtn.disabled = false;
        submitBtn.textContent = originalText;
    }
}

// =============================================================================
// PROBLEM IMAGE RESIZE FUNCTIONALITY
// =============================================================================

function setupProblemImageResize() {
    const scrollContainer = document.getElementById('problem-scroll-container');
    const resizeHandle = document.getElementById('problem-resize-handle');

    if (!scrollContainer || !resizeHandle) {
        console.warn('Problem scroll container or resize handle not found');
        return;
    }
    if (problemResizeHandlersBound) return;
    problemResizeHandlersBound = true;

    let isResizing = false;
    let startY = 0;
    let startHeight = 0;

    // Mouse down on resize handle
    resizeHandle.addEventListener('mousedown', (e) => {
        isResizing = true;
        startY = e.clientY;
        startHeight = scrollContainer.offsetHeight;

        // Prevent text selection during resize
        e.preventDefault();
        document.body.style.userSelect = 'none';
        document.body.style.cursor = 'ns-resize';
    });

    // Mouse move - resize
    document.addEventListener('mousemove', (e) => {
        if (!isResizing) return;

        const deltaY = e.clientY - startY;
        const newHeight = startHeight + deltaY;

        // Enforce minimum and maximum heights
        const minHeight = 200; // Minimum 200px
        const maxHeight = scrollContainer.dataset.maxImageHeight
            ? parseFloat(scrollContainer.dataset.maxImageHeight)
            : window.innerHeight * 0.9; // Fallback to 90% of viewport if not set

        if (newHeight >= minHeight && newHeight <= maxHeight) {
            scrollContainer.style.height = `${newHeight}px`;
        } else if (newHeight < minHeight) {
            scrollContainer.style.height = `${minHeight}px`;
        } else if (newHeight > maxHeight) {
            scrollContainer.style.height = `${maxHeight}px`;
        }
    });

    // Mouse up - stop resizing and save height
    document.addEventListener('mouseup', () => {
        if (isResizing) {
            isResizing = false;
            document.body.style.userSelect = '';
            document.body.style.cursor = '';
        }
    });
}
