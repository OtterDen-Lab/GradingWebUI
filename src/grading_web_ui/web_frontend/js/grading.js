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
let problemComparisonSortListenerBound = false;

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

function cloneDefaultSubjectiveBuckets() {
    return DEFAULT_SUBJECTIVE_BUCKETS.map((bucket) => ({ ...bucket }));
}

function sanitizeSubjectiveBucketId(label, fallbackIndex = 1) {
    const slug = (label || '')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '_')
        .replace(/^_+|_+$/g, '');
    return slug || `bucket_${fallbackIndex}`;
}

function bucketColorFromSeed(seedText) {
    const seed = String(seedText || 'bucket');
    let hash = 0;
    for (let i = 0; i < seed.length; i += 1) {
        hash = ((hash << 5) - hash) + seed.charCodeAt(i);
        hash |= 0;
    }
    const hue = Math.abs(hash) % 360;
    return `hsl(${hue}, 70%, 45%)`;
}

function getBucketColor(bucket, fallbackIndex = 1) {
    const explicitColor = (bucket?.color || '').trim();
    if (explicitColor) {
        return explicitColor;
    }
    const seed = bucket?.id || bucket?.label || `bucket_${fallbackIndex}`;
    return bucketColorFromSeed(seed);
}

function normalizeSubjectiveBuckets(rawBuckets = []) {
    return rawBuckets.map((bucket, index) => {
        const bucketLabel = (bucket?.label || '').trim() || `Bucket ${index + 1}`;
        const bucketId = (bucket?.id || '').trim() || sanitizeSubjectiveBucketId(bucketLabel, index + 1);
        return {
            id: bucketId,
            label: bucketLabel,
            color: getBucketColor({ id: bucketId, label: bucketLabel, color: bucket?.color }, index + 1)
        };
    });
}

function isGroupingMode(gradingMode) {
    return gradingMode === 'subjective' || gradingMode === 'tag';
}

function isTagMode(gradingMode) {
    return gradingMode === 'tag';
}

function normalizeGradingMode(gradingMode) {
    if (isGroupingMode(gradingMode)) return gradingMode;
    return 'calculation';
}

function normalizeTagIds(tagIds = []) {
    const normalized = [];
    const seen = new Set();
    tagIds.forEach((tagId) => {
        if (tagId === null || tagId === undefined) return;
        const value = String(tagId || '').trim();
        if (!value || seen.has(value)) return;
        seen.add(value);
        normalized.push(value);
    });
    normalized.sort();
    return normalized;
}

function parseTagSignature(signature) {
    if (!signature) return [];
    return normalizeTagIds(String(signature).split(TAG_SIGNATURE_DELIMITER));
}

function buildTagSignature(tagIds) {
    return normalizeTagIds(tagIds).join(TAG_SIGNATURE_DELIMITER);
}

function getBucketLabelMap(settings) {
    const labelMap = new Map();
    (settings?.buckets || []).forEach((bucket) => {
        if (!bucket?.id) return;
        labelMap.set(bucket.id, bucket.label || bucket.id);
    });
    return labelMap;
}

function formatTagSignatureLabel(signature, settings) {
    const tagIds = parseTagSignature(signature);
    if (tagIds.length === 0) return '(no tags)';
    const labelMap = getBucketLabelMap(settings);
    return tagIds.map((tagId) => labelMap.get(tagId) || tagId).join(' + ');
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

async function loadSubjectiveSettings(problemNumber, force = false) {
    if (!currentSession || !problemNumber) return null;
    if (!force && subjectiveSettingsByProblem.has(problemNumber)) {
        currentSubjectiveSettings = subjectiveSettingsByProblem.get(problemNumber);
        return currentSubjectiveSettings;
    }

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/subjective-settings/${problemNumber}`);
        if (!response.ok) {
            const message = await response.text();
            throw new Error(`Failed to load subjective settings: ${message}`);
        }
        const payload = await response.json();
        const settings = {
            problem_number: problemNumber,
            grading_mode: normalizeGradingMode(payload.grading_mode),
            buckets: normalizeSubjectiveBuckets(
                Array.isArray(payload.buckets) && payload.buckets.length > 0
                    ? payload.buckets
                    : cloneDefaultSubjectiveBuckets()
            ),
            bucket_usage: payload.bucket_usage || {},
            triaged_count: payload.triaged_count || 0,
            finalized_count: payload.finalized_count || 0,
            untriaged_count: payload.untriaged_count || 0,
            total_count: payload.total_count || 0
        };
        subjectiveSettingsByProblem.set(problemNumber, settings);
        currentSubjectiveSettings = settings;
        return settings;
    } catch (error) {
        console.error('Failed to load subjective settings:', error);
        const fallback = {
            problem_number: problemNumber,
            grading_mode: 'calculation',
            buckets: normalizeSubjectiveBuckets(cloneDefaultSubjectiveBuckets()),
            bucket_usage: {},
            triaged_count: 0,
            finalized_count: 0,
            untriaged_count: 0,
            total_count: 0
        };
        subjectiveSettingsByProblem.set(problemNumber, fallback);
        currentSubjectiveSettings = fallback;
        return fallback;
    }
}

function getCurrentSubjectiveSettings() {
    if (!currentSubjectiveSettings || Number(currentSubjectiveSettings.problem_number) !== Number(currentProblemNumber)) {
        const cached = subjectiveSettingsByProblem.get(Number(currentProblemNumber));
        if (cached) {
            currentSubjectiveSettings = cached;
        }
    }
    return currentSubjectiveSettings;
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

function applyLocalSubjectiveStateUpdate({
    triagedCount = null,
    untriagedCount = null,
    finalizedCount = null,
    bucketUsage = null,
    previousBucketId = null,
    bucketId = null
} = {}) {
    const settings = getCurrentSubjectiveSettings();
    if (!settings || !isGroupingMode(settings.grading_mode)) {
        return;
    }

    settings.triaged_count = toNonNegativeNumber(
        triagedCount,
        settings.triaged_count
    );
    settings.untriaged_count = toNonNegativeNumber(
        untriagedCount,
        settings.untriaged_count
    );
    settings.finalized_count = toNonNegativeNumber(
        finalizedCount,
        settings.finalized_count
    );

    if (bucketUsage && typeof bucketUsage === 'object') {
        settings.bucket_usage = { ...bucketUsage };
    } else {
        const usage = { ...(settings.bucket_usage || {}) };
        if (previousBucketId && previousBucketId !== bucketId) {
            usage[previousBucketId] = Math.max(
                0,
                toNonNegativeNumber(usage[previousBucketId], 0) - 1
            );
        }
        if (bucketId && previousBucketId !== bucketId) {
            usage[bucketId] = toNonNegativeNumber(usage[bucketId], 0) + 1;
        }
        settings.bucket_usage = usage;
    }

    if (currentProblem && isGroupingMode(currentProblem.grading_mode)) {
        currentProblem.subjective_triaged_count = settings.triaged_count;
        currentProblem.subjective_untriaged_count = settings.untriaged_count;
    }

    subjectiveSettingsByProblem.set(Number(currentProblemNumber), settings);
    currentSubjectiveSettings = settings;
    renderSubjectiveBucketButtons();
    renderSubjectiveBucketFilter();
    renderSubjectiveBucketHistogram();
    updateSubjectiveFinalizeButton();
    refreshOverallProgressFromCachedStats();
}

function renderSubjectiveBucketButtons() {
    const container = document.getElementById('subjective-bucket-buttons');
    const settings = getCurrentSubjectiveSettings();
    if (!container) return;

    container.innerHTML = '';
    if (!settings || !Array.isArray(settings.buckets)) return;
    const tagMode = isTagMode(settings.grading_mode);
    let tagUsage = null;
    if (tagMode) {
        tagUsage = {};
        Object.entries(settings.bucket_usage || {}).forEach(([signature, count]) => {
            const numericCount = Number(count || 0);
            if (numericCount <= 0) return;
            parseTagSignature(signature).forEach((tagId) => {
                tagUsage[tagId] = Number(tagUsage[tagId] || 0) + numericCount;
            });
        });
    }

    settings.buckets.forEach((bucket) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'subjective-bucket-btn';
        const isSelected = tagMode
            ? selectedSubjectiveTagIds.has(bucket.id)
            : selectedSubjectiveBucketId === bucket.id;
        if (isSelected) {
            button.classList.add('selected');
        }
        const bucketColor = getBucketColor(bucket);
        button.style.borderColor = bucketColor;
        if (isSelected) {
            button.style.boxShadow = `0 0 0 2px ${bucketColor}33`;
        }
        const usage = tagMode
            ? Number(tagUsage?.[bucket.id] || 0)
            : Number(settings.bucket_usage?.[bucket.id] || 0);
        button.textContent = usage > 0 ? `${bucket.label} (${usage})` : bucket.label;
        button.onclick = async () => {
            if (tagMode) {
                if (selectedSubjectiveTagIds.has(bucket.id)) {
                    selectedSubjectiveTagIds.delete(bucket.id);
                } else {
                    selectedSubjectiveTagIds.add(bucket.id);
                }
            } else {
                selectedSubjectiveBucketId = bucket.id;
            }
            renderSubjectiveBucketButtons();
            renderSubjectiveBucketHistogram();
            if (!tagMode && settings.grading_mode === 'subjective' && currentProblem && !currentProblem.graded) {
                await submitSubjectiveTriage({ triggeredByBucketClick: true });
            }
        };
        container.appendChild(button);
    });
}

function renderSubjectiveBucketFilter() {
    const select = document.getElementById('subjective-view-filter');
    const settings = getCurrentSubjectiveSettings();
    if (!select || !settings) return;

    const previous = activeSubjectiveBucketFilter || '';
    select.innerHTML = '';

    const allOption = document.createElement('option');
    allOption.value = '';
    allOption.textContent = 'All (normal flow)';
    select.appendChild(allOption);

    const usageMap = settings.bucket_usage || {};
    if (isTagMode(settings.grading_mode)) {
        const entries = Object.entries(usageMap)
            .filter(([, count]) => Number(count || 0) > 0)
            .sort((a, b) => Number(b[1] || 0) - Number(a[1] || 0));
        entries.forEach(([signature, count]) => {
            const option = document.createElement('option');
            option.value = signature;
            option.textContent = `${formatTagSignatureLabel(signature, settings)} (${Number(count || 0)})`;
            select.appendChild(option);
        });
    } else {
        settings.buckets.forEach((bucket) => {
            const usage = Number(usageMap[bucket.id] || 0);
            if (usage <= 0) return;
            const option = document.createElement('option');
            option.value = bucket.id;
            option.textContent = `${bucket.label} (${usage})`;
            select.appendChild(option);
        });
    }

    const hasPrevious = [...select.options].some((opt) => opt.value === previous);
    activeSubjectiveBucketFilter = hasPrevious ? previous : '';
    select.value = activeSubjectiveBucketFilter;
}

function renderSubjectiveBucketHistogram() {
    const container = document.getElementById('subjective-bucket-histogram');
    const settings = getCurrentSubjectiveSettings();
    if (!container || !settings || !isGroupingMode(settings.grading_mode)) {
        if (container) container.innerHTML = '';
        return;
    }

    const tagMode = isTagMode(settings.grading_mode);
    const buckets = settings.buckets || [];
    const usage = settings.bucket_usage || {};
    const triagedTotal = Math.max(Number(settings.triaged_count || 0), 0);
    const untriaged = Math.max(Number(settings.untriaged_count || 0), 0);
    const rows = [];

    if (tagMode) {
        const tagUsage = {};
        Object.entries(usage).forEach(([signature, count]) => {
            const numericCount = Number(count || 0);
            if (numericCount <= 0) return;
            parseTagSignature(signature).forEach((tagId) => {
                tagUsage[tagId] = Number(tagUsage[tagId] || 0) + numericCount;
            });
        });
        buckets.forEach((bucket) => {
            rows.push({
                id: bucket.id,
                label: bucket.label,
                color: getBucketColor(bucket),
                count: Number(tagUsage[bucket.id] || 0),
                selected: selectedSubjectiveTagIds.has(bucket.id)
            });
        });
    } else {
        buckets.forEach((bucket) => {
            rows.push({
                id: bucket.id,
                label: bucket.label,
                color: getBucketColor(bucket),
                count: Number(usage[bucket.id] || 0),
                selected: selectedSubjectiveBucketId === bucket.id
            });
        });
    }
    const maxBucketCount = Math.max(1, ...rows.map((row) => row.count));
    const canAssignFromHistogram = Boolean(currentProblem && !currentProblem.graded);

    container.innerHTML = '';

    const title = document.createElement('div');
    title.style.cssText = 'font-size: 12px; color: var(--gray-700); margin-bottom: 6px; font-weight: 600;';
    if (tagMode) {
        title.textContent = canAssignFromHistogram
            ? 'Tag Distribution (click row to toggle)'
            : 'Tag Distribution (triaged responses)';
    } else {
        title.textContent = canAssignFromHistogram
            ? 'Bucket Distribution (click row to assign)'
            : 'Bucket Distribution (triaged responses)';
    }
    container.appendChild(title);

    rows.forEach((rowData) => {
        const count = Number(rowData.count || 0);
        const relativePct = (count / maxBucketCount) * 100;
        const sharePct = triagedTotal > 0 ? (count / triagedTotal) * 100 : 0;

        const row = document.createElement('div');
        row.className = 'subjective-histogram-row';
        if (canAssignFromHistogram) {
            row.classList.add('clickable');
        }
        if (rowData.selected) {
            row.classList.add('selected');
        }
        row.dataset.bucketId = rowData.id;

        const label = document.createElement('div');
        label.textContent = `${rowData.label} (${sharePct.toFixed(0)}%)`;

        const track = document.createElement('div');
        track.className = 'subjective-histogram-track';
        const fill = document.createElement('div');
        fill.className = 'subjective-histogram-fill';
        fill.style.width = `${Math.max(0, Math.min(100, relativePct))}%`;
        fill.style.background = rowData.color;
        track.appendChild(fill);

        const value = document.createElement('div');
        value.style.textAlign = 'right';
        value.textContent = String(count);

        row.appendChild(label);
        row.appendChild(track);
        row.appendChild(value);

        if (canAssignFromHistogram) {
            row.onclick = async () => {
                if (tagMode) {
                    if (selectedSubjectiveTagIds.has(rowData.id)) {
                        selectedSubjectiveTagIds.delete(rowData.id);
                    } else {
                        selectedSubjectiveTagIds.add(rowData.id);
                    }
                    renderSubjectiveBucketHistogram();
                    renderSubjectiveBucketButtons();
                    return;
                }
                selectedSubjectiveBucketId = rowData.id;
                renderSubjectiveBucketHistogram();
                await submitSubjectiveTriage({ triggeredByBucketClick: true });
            };
        }

        container.appendChild(row);
    });

    if (untriaged > 0) {
        const remaining = document.createElement('div');
        remaining.style.cssText = 'margin-top: 4px; font-size: 12px; color: var(--gray-700);';
        const estimatedBlank = getEstimatedRemainingBlankCount();
        if (estimatedBlank > 0) {
            remaining.textContent = `Remaining untriaged: ${untriaged} (est. blank: ${estimatedBlank})`;
        } else {
            remaining.textContent = `Remaining untriaged: ${untriaged}`;
        }
        container.appendChild(remaining);
    }
}

function renderSubjectiveBucketEditor() {
    const editor = document.getElementById('subjective-bucket-editor');
    const settings = getCurrentSubjectiveSettings();
    if (!editor || !settings) return;

    const problemNumber = Number(currentProblemNumber);
    const draftBuckets = subjectiveBucketDraftByProblem.get(problemNumber) || [];
    const isTag = isTagMode(settings.grading_mode);
    editor.innerHTML = '';

    if (draftBuckets.length === 0) {
        const emptyState = document.createElement('div');
        emptyState.style.cssText = 'padding: 10px; border: 1px dashed var(--gray-300); border-radius: 6px; font-size: 13px; color: var(--gray-700);';
        emptyState.textContent = isTag
            ? 'No tags configured in this draft yet. Use "+ Add Tag" or "Reset to Defaults".'
            : 'No buckets configured in this draft yet. Use "+ Add Bucket" or "Reset to Defaults".';
        editor.appendChild(emptyState);
        return;
    }

    draftBuckets.forEach((bucket, index) => {
        const row = document.createElement('div');
        row.className = 'subjective-bucket-row';
        row.dataset.bucketId = bucket.id;

        const labelInput = document.createElement('input');
        labelInput.type = 'text';
        labelInput.value = bucket.label || '';
        labelInput.placeholder = isTag ? 'Tag label' : 'Bucket label';
        labelInput.oninput = (event) => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft || !draft[index]) return;
            draft[index].label = event.target.value;
        };

        const colorInput = document.createElement('input');
        colorInput.type = 'text';
        colorInput.value = getBucketColor(bucket, index + 1);
        colorInput.placeholder = '#hex color';
        colorInput.oninput = (event) => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft || !draft[index]) return;
            const value = (event.target.value || '').trim();
            draft[index].color = value || null;
        };

        const controls = document.createElement('div');
        controls.style.display = 'flex';
        controls.style.gap = '4px';
        controls.style.justifyContent = 'flex-end';

        const moveUpBtn = document.createElement('button');
        moveUpBtn.type = 'button';
        moveUpBtn.className = 'btn btn-secondary btn-small';
        moveUpBtn.textContent = 'Up';
        moveUpBtn.disabled = index === 0;
        moveUpBtn.onclick = () => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft || index === 0) return;
            const movedBucket = draft.splice(index, 1)[0];
            draft.splice(index - 1, 0, movedBucket);
            renderSubjectiveBucketEditor();
        };

        const moveDownBtn = document.createElement('button');
        moveDownBtn.type = 'button';
        moveDownBtn.className = 'btn btn-secondary btn-small';
        moveDownBtn.textContent = 'Down';
        moveDownBtn.disabled = index === draftBuckets.length - 1;
        moveDownBtn.onclick = () => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft || index >= draft.length - 1) return;
            const movedBucket = draft.splice(index, 1)[0];
            draft.splice(index + 1, 0, movedBucket);
            renderSubjectiveBucketEditor();
        };

        const removeBtn = document.createElement('button');
        removeBtn.type = 'button';
        removeBtn.className = 'btn btn-secondary btn-small';
        removeBtn.textContent = 'Remove';
        removeBtn.onclick = () => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft) return;
            draft.splice(index, 1);
            renderSubjectiveBucketEditor();
        };

        controls.appendChild(moveUpBtn);
        controls.appendChild(moveDownBtn);
        controls.appendChild(removeBtn);

        row.appendChild(labelInput);
        row.appendChild(colorInput);
        row.appendChild(controls);
        editor.appendChild(row);
    });
}

function buildBucketDraftFromSettings(problemNumber = Number(currentProblemNumber)) {
    const settings = subjectiveSettingsByProblem.get(problemNumber) || getCurrentSubjectiveSettings();
    let sourceBuckets = [];
    if (Array.isArray(settings?.buckets) && settings.buckets.length > 0) {
        sourceBuckets = settings.buckets;
    } else {
        sourceBuckets = cloneDefaultSubjectiveBuckets();
    }
    const draftBuckets = normalizeSubjectiveBuckets(sourceBuckets).map((bucket) => ({ ...bucket }));
    subjectiveBucketDraftByProblem.set(problemNumber, draftBuckets);
    return draftBuckets;
}

function buildDefaultBucketDraft(problemNumber = Number(currentProblemNumber)) {
    const draftBuckets = normalizeSubjectiveBuckets(cloneDefaultSubjectiveBuckets())
        .map((bucket) => ({ ...bucket }));
    subjectiveBucketDraftByProblem.set(problemNumber, draftBuckets);
    return draftBuckets;
}

function openSubjectiveBucketDialog() {
    const settings = getCurrentSubjectiveSettings();
    if (!settings) return;

    const problemNumber = Number(currentProblemNumber);
    if (!subjectiveBucketDraftByProblem.has(problemNumber)) {
        buildBucketDraftFromSettings(problemNumber);
    }
    activeSubjectiveBucketEditorProblemNumber = problemNumber;
    renderSubjectiveBucketEditor();

    const title = document.getElementById('subjective-bucket-dialog-title');
    if (title) {
        title.textContent = isTagMode(settings.grading_mode)
            ? `Manage Tags (Problem ${problemNumber})`
            : `Manage Buckets (Problem ${problemNumber})`;
    }

    const dialog = document.getElementById('subjective-bucket-dialog');
    if (dialog) {
        dialog.style.display = 'flex';
    }
}

function closeSubjectiveBucketDialog(options = {}) {
    const { discardDraft = false } = options;
    const problemNumber = Number(activeSubjectiveBucketEditorProblemNumber || currentProblemNumber);
    if (discardDraft && problemNumber) {
        subjectiveBucketDraftByProblem.delete(problemNumber);
    }
    activeSubjectiveBucketEditorProblemNumber = null;
    const dialog = document.getElementById('subjective-bucket-dialog');
    if (dialog) {
        dialog.style.display = 'none';
    }
}

function collectBucketsFromEditor() {
    const problemNumber = Number(currentProblemNumber);
    const draft = subjectiveBucketDraftByProblem.get(problemNumber);
    if (!draft) return [];

    const usedIds = new Set();
    return draft.map((bucket, idx) => {
        const label = (bucket?.label || '').trim();
        let bucketId = (bucket?.id || '').trim();
        if (!bucketId) {
            bucketId = sanitizeSubjectiveBucketId(label, idx + 1);
        }
        while (usedIds.has(bucketId)) {
            bucketId = `${bucketId}_${idx + 1}`;
        }
        usedIds.add(bucketId);
        const bucketColor = getBucketColor(
            { id: bucketId, label: label || `Bucket ${idx + 1}`, color: (bucket?.color || '').trim() || null },
            idx + 1
        );
        return {
            id: bucketId,
            label: label || `Bucket ${idx + 1}`,
            color: bucketColor
        };
    });
}

function syncSubjectiveBucketsFromEditor() {
    const problemNumber = Number(currentProblemNumber);
    const normalized = collectBucketsFromEditor();
    if (!normalized.length) return;
    subjectiveBucketDraftByProblem.set(
        problemNumber,
        normalized.map((bucket) => ({ ...bucket }))
    );
}

async function saveSubjectiveSettings() {
    const settings = getCurrentSubjectiveSettings();
    if (!settings || !currentSession || !currentProblemNumber) return;

    const problemNumber = Number(currentProblemNumber);
    const hasDraft = subjectiveBucketDraftByProblem.has(problemNumber);
    syncSubjectiveBucketsFromEditor();
    let buckets = collectBucketsFromEditor();
    // When switching into subjective mode, the editor may not be rendered yet.
    // Fall back to in-memory settings/defaults so mode toggle can persist cleanly.
    if (buckets.length === 0) {
        if (!hasDraft && Array.isArray(settings.buckets) && settings.buckets.length > 0) {
            buckets = normalizeSubjectiveBuckets(settings.buckets);
        } else if (!hasDraft && isGroupingMode(settings.grading_mode)) {
            buckets = normalizeSubjectiveBuckets(cloneDefaultSubjectiveBuckets());
        }
    }
    if (buckets.length === 0 && isGroupingMode(settings.grading_mode)) {
        alert('At least one bucket/tag is required in subjective or tag mode. Open "Manage Buckets" to add one.');
        return;
    }

    const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/subjective-settings`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            problem_number: Number(currentProblemNumber),
            grading_mode: settings.grading_mode,
            buckets
        })
    });

    let payload = null;
    try {
        payload = await response.json();
    } catch (_error) {
        payload = null;
    }

    if (!response.ok) {
        throw new Error(payload?.detail || 'Failed to save subjective settings');
    }

    const updated = {
        problem_number: Number(currentProblemNumber),
        grading_mode: normalizeGradingMode(payload.grading_mode || settings.grading_mode),
        buckets: normalizeSubjectiveBuckets(payload.buckets || buckets),
        bucket_usage: payload.bucket_usage || {},
        triaged_count: payload.triaged_count || 0,
        finalized_count: payload.finalized_count || 0,
        untriaged_count: payload.untriaged_count || 0,
        total_count: payload.total_count || settings.total_count || 0
    };
    subjectiveSettingsByProblem.set(Number(currentProblemNumber), updated);
    currentSubjectiveSettings = updated;
    subjectiveBucketDraftByProblem.delete(Number(currentProblemNumber));

    if (selectedSubjectiveBucketId && !updated.buckets.some((b) => b.id === selectedSubjectiveBucketId)) {
        selectedSubjectiveBucketId = null;
    }
    renderSubjectiveBucketEditor();
    renderSubjectiveBucketButtons();
    renderSubjectiveBucketFilter();
    renderSubjectiveBucketHistogram();
    updateSubjectiveFinalizeButton();
}

function applyGradingModeUI() {
    const settings = getCurrentSubjectiveSettings();
    const mode = settings?.grading_mode || 'calculation';
    const gradingModeSelect = document.getElementById('grading-mode-select');
    const calculationRow = document.getElementById('calculation-input-row');
    const subjectivePanel = document.getElementById('subjective-grading-panel');
    const subjectiveModeHelp = document.getElementById('subjective-mode-help');
    const manageBucketsBtn = document.getElementById('subjective-manage-buckets-btn');
    const addBucketBtn = document.getElementById('subjective-add-bucket-btn');
    const resetDefaultsBtn = document.getElementById('subjective-reset-default-buckets-btn');
    const clearBucketsBtn = document.getElementById('subjective-clear-buckets-btn');
    const submitGradeBtn = document.getElementById('submit-grade-btn');
    const subjectiveAssignBtn = document.getElementById('subjective-assign-btn');
    const subjectiveClearBtn = document.getElementById('subjective-clear-btn');
    const subjectiveFinalizeBtn = document.getElementById('subjective-finalize-btn');
    const subjectiveReopenBtn = document.getElementById('subjective-reopen-btn');

    const isGrouping = isGroupingMode(mode);
    const tagMode = isTagMode(mode);
    if (gradingModeSelect) {
        gradingModeSelect.value = mode;
    }
    if (calculationRow) {
        calculationRow.style.display = isGrouping ? 'none' : 'flex';
    }
    if (subjectivePanel) {
        subjectivePanel.style.display = isGrouping ? 'block' : 'none';
    }
    if (subjectiveModeHelp) {
        subjectiveModeHelp.textContent = tagMode
            ? 'Select one or more tags, then apply and move to the next response. Scores are assigned later.'
            : 'Sort this response into a bucket first. Scores are assigned later.';
    }
    if (manageBucketsBtn) {
        manageBucketsBtn.textContent = tagMode ? 'Manage Tags' : 'Manage Buckets';
    }
    if (addBucketBtn) {
        addBucketBtn.textContent = tagMode ? '+ Add Tag' : '+ Add Bucket';
    }
    if (resetDefaultsBtn) {
        resetDefaultsBtn.textContent = tagMode ? 'Reset Tags to Defaults' : 'Reset Buckets to Defaults';
    }
    if (clearBucketsBtn) {
        clearBucketsBtn.textContent = tagMode ? 'Clear Tags' : 'Clear Buckets';
    }
    if (submitGradeBtn) {
        submitGradeBtn.style.display = isGrouping ? 'none' : 'inline-block';
    }
    if (subjectiveAssignBtn) {
        subjectiveAssignBtn.style.display = isGrouping ? 'inline-block' : 'none';
        subjectiveAssignBtn.textContent = tagMode ? 'Apply Tags & Next' : 'Assign Bucket & Next';
    }
    if (subjectiveClearBtn) {
        subjectiveClearBtn.style.display = isGrouping ? 'inline-block' : 'none';
        subjectiveClearBtn.textContent = tagMode ? 'Clear Tags' : 'Clear Bucket';
    }
    if (subjectiveFinalizeBtn && !isGrouping) {
        subjectiveFinalizeBtn.style.display = 'none';
    }
    if (subjectiveReopenBtn && !isGrouping) {
        subjectiveReopenBtn.style.display = 'none';
    }
    if (subjectiveFinalizeBtn && isGrouping) {
        subjectiveFinalizeBtn.textContent = tagMode ? 'Finalize Tag Scores' : 'Finalize Subjective Scores';
    }

    if (isGrouping) {
        renderSubjectiveBucketButtons();
        renderSubjectiveBucketFilter();
        renderSubjectiveBucketHistogram();
        renderSubjectiveBucketEditor();
    }
    updateSubjectiveFinalizeButton();
}

function updateSubjectiveFinalizeButton() {
    const finalizeBtn = document.getElementById('subjective-finalize-btn');
    const reopenBtn = document.getElementById('subjective-reopen-btn');
    const settings = getCurrentSubjectiveSettings();
    if (!finalizeBtn || !reopenBtn) return;

    if (!settings || !isGroupingMode(settings.grading_mode)) {
        finalizeBtn.style.display = 'none';
        finalizeBtn.disabled = true;
        finalizeBtn.title = '';
        reopenBtn.style.display = 'none';
        reopenBtn.disabled = true;
        reopenBtn.title = '';
        return;
    }

    const untriagedCount = Number(settings.untriaged_count || 0);
    const triagedCount = Number(settings.triaged_count || 0);
    const finalizedCount = Number(settings.finalized_count || 0);
    const canFinalize = untriagedCount === 0 && triagedCount > 0;
    const canReopen = finalizedCount > 0;
    const tagMode = isTagMode(settings.grading_mode);

    finalizeBtn.style.display = canFinalize ? 'inline-block' : 'none';
    finalizeBtn.disabled = !canFinalize;
    finalizeBtn.textContent = tagMode ? 'Finalize Tag Scores' : 'Finalize Subjective Scores';
    if (untriagedCount > 0) {
        finalizeBtn.title = tagMode
            ? `${untriagedCount} responses still need tag assignments`
            : `${untriagedCount} responses still need bucket assignments`;
    } else if (triagedCount === 0) {
        finalizeBtn.title = 'No triaged responses to finalize';
    } else {
        finalizeBtn.title = '';
    }

    reopenBtn.style.display = canReopen ? 'inline-block' : 'none';
    reopenBtn.disabled = !canReopen;
    reopenBtn.textContent = `${tagMode ? 'Adjust Tag Scores' : 'Adjust Bucket Scores'} (P${currentProblemNumber})`;
    if (canReopen) {
        reopenBtn.title = `${finalizedCount} finalized responses can be rescored`;
    } else {
        reopenBtn.title = '';
    }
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

// Setup score sync between slider and input (slider removed, keeping function for compatibility)
function setupScoreSync() {
    // Slider has been removed - this function is now a no-op
    // Kept for compatibility with existing calls
}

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

    // Initial score sync setup
    setupScoreSync();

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
            renderSubjectiveBucketButtons();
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

    // Number keys 0-9 or dash (-) - quick score entry (but not when typing in rubric table or other inputs)
    // Also ignore if any modifier keys are pressed (Cmd/Ctrl/Alt for browser shortcuts like zoom)
    if ((/^[0-9]$/.test(e.key) || e.key === '-') &&
        !e.metaKey && !e.ctrlKey && !e.altKey && // Ignore if modifier keys are held
        e.target.tagName !== 'INPUT' &&
        e.target.tagName !== 'SELECT' &&
        e.target.tagName !== 'TEXTAREA' &&
        !e.target.isContentEditable &&
        e.target.id !== 'score-input' &&
        e.target.id !== 'feedback-input' &&
        e.target.id !== 'max-points-input' &&
        !e.target.classList.contains('rubric-points') &&
        !e.target.classList.contains('rubric-description')) {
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

    // Re-attach event listeners
    setupScoreSync();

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
        loadAiGradingNotes(currentSession.id, currentProblemNumber);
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

async function submitSubjectiveTriage(options = {}) {
    if (!currentProblem) return;
    const mode = getCurrentSubjectiveSettings()?.grading_mode;
    if (!isGroupingMode(mode)) {
        alert('Grouping mode is not enabled for this problem.');
        return;
    }
    if (subjectiveAssignInFlight) {
        return;
    }
    const tagMode = isTagMode(mode);
    const selectedTagIds = tagMode ? normalizeTagIds(Array.from(selectedSubjectiveTagIds)) : [];
    if (tagMode) {
        if (selectedTagIds.length === 0) {
            alert('Select at least one tag before applying.');
            return;
        }
    } else if (!selectedSubjectiveBucketId) {
        alert('Select a bucket before assigning.');
        return;
    }

    const notes = document.getElementById('subjective-notes-input').value.trim();
    const previousBucketId = currentProblem.subjective_bucket_id || null;
    const resolvedBucketId = tagMode
        ? buildTagSignature(selectedTagIds)
        : selectedSubjectiveBucketId;
    const assignBtn = document.getElementById('subjective-assign-btn');
    const originalText = assignBtn.textContent;
    subjectiveAssignInFlight = true;
    assignBtn.disabled = true;
    assignBtn.textContent = options.triggeredByBucketClick
        ? 'Applying...'
        : (tagMode ? 'Applying Tags...' : 'Assigning...');

    try {
        const body = {
            notes: notes || null
        };
        if (tagMode) {
            body.tag_ids = selectedTagIds;
        } else {
            body.bucket_id = resolvedBucketId;
        }
        const response = await fetch(`${API_BASE}/problems/${currentProblem.id}/subjective-triage`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        });
        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }

        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to assign subjective bucket');
        }
        const appliedBucketId = payload?.bucket_id || resolvedBucketId;

        applyLocalSubjectiveStateUpdate({
            triagedCount: payload?.triaged_count,
            untriagedCount: payload?.untriaged_count,
            finalizedCount: payload?.finalized_count,
            bucketUsage: payload?.bucket_usage,
            previousBucketId,
            bucketId: appliedBucketId
        });
        currentProblem.subjective_bucket_id = appliedBucketId;
        currentProblem.subjective_notes = notes || '';
        currentProblem.subjective_triaged = true;
        if (tagMode) {
            selectedSubjectiveTagIds = new Set(parseTagSignature(appliedBucketId));
        } else {
            selectedSubjectiveBucketId = appliedBucketId;
        }

        await loadNextProblem();
    } catch (error) {
        console.error('Failed to assign subjective bucket:', error);
        alert(error.message || 'Failed to assign subjective bucket');
    } finally {
        subjectiveAssignInFlight = false;
        assignBtn.disabled = false;
        assignBtn.textContent = originalText;
    }
}

async function clearSubjectiveTriage() {
    if (!currentProblem) return;
    if (!isGroupingMode(getCurrentSubjectiveSettings()?.grading_mode)) {
        return;
    }

    const clearBtn = document.getElementById('subjective-clear-btn');
    const originalText = clearBtn.textContent;
    const previousBucketId = currentProblem.subjective_bucket_id || null;
    clearBtn.disabled = true;
    clearBtn.textContent = 'Clearing...';
    try {
        const response = await fetch(`${API_BASE}/problems/${currentProblem.id}/subjective-triage`, {
            method: 'DELETE'
        });
        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }
        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to clear subjective triage');
        }
        selectedSubjectiveBucketId = null;
        selectedSubjectiveTagIds = new Set();
        currentProblem.subjective_bucket_id = null;
        currentProblem.subjective_notes = '';
        currentProblem.subjective_triaged = false;
        document.getElementById('subjective-notes-input').value = '';
        applyLocalSubjectiveStateUpdate({
            triagedCount: payload?.triaged_count,
            untriagedCount: payload?.untriaged_count,
            finalizedCount: payload?.finalized_count,
            bucketUsage: payload?.bucket_usage,
            previousBucketId,
            bucketId: null
        });
    } catch (error) {
        console.error('Failed to clear subjective triage:', error);
        alert(error.message || 'Failed to clear subjective triage');
    } finally {
        clearBtn.disabled = false;
        clearBtn.textContent = originalText;
    }
}

function captureSubjectiveFinalizeDraft(problemNumber = Number(currentProblemNumber)) {
    if (!problemNumber) return;
    const rows = [...document.querySelectorAll('#subjective-finalize-rows .subjective-finalize-row')];
    if (rows.length === 0) return;

    const draft = {};
    let hasValues = false;
    rows.forEach((row) => {
        const bucketId = row.dataset.bucketId;
        if (!bucketId) return;
        const scoreInput = row.querySelector('.subjective-finalize-score');
        const feedbackInput = row.querySelector('.subjective-finalize-feedback');
        const score = (scoreInput?.value || '').trim();
        const feedback = (feedbackInput?.value || '').trim();
        draft[bucketId] = { score, feedback };
        if (score || feedback) {
            hasValues = true;
        }
    });

    if (hasValues) {
        subjectiveFinalizeDraftByProblem.set(Number(problemNumber), draft);
    } else {
        subjectiveFinalizeDraftByProblem.delete(Number(problemNumber));
    }
}

function restoreSubjectiveFinalizeDraft(problemNumber = Number(currentProblemNumber)) {
    const draft = subjectiveFinalizeDraftByProblem.get(Number(problemNumber));
    if (!draft) return;

    const rows = [...document.querySelectorAll('#subjective-finalize-rows .subjective-finalize-row')];
    rows.forEach((row) => {
        const bucketId = row.dataset.bucketId;
        const bucketDraft = draft[bucketId];
        if (!bucketDraft) return;
        const scoreInput = row.querySelector('.subjective-finalize-score');
        const feedbackInput = row.querySelector('.subjective-finalize-feedback');
        if (scoreInput) {
            scoreInput.value = bucketDraft.score || '';
        }
        if (feedbackInput) {
            feedbackInput.value = bucketDraft.feedback || '';
        }
    });
}

function clearSubjectiveFinalizeDraft(problemNumber = Number(currentProblemNumber)) {
    subjectiveFinalizeDraftByProblem.delete(Number(problemNumber));
}

function closeSubjectiveFinalizeDialog(options = {}) {
    const { preserveDraft = true } = options;
    if (preserveDraft) {
        captureSubjectiveFinalizeDraft();
    }
    const dialog = document.getElementById('subjective-finalize-dialog');
    if (dialog) {
        dialog.style.display = 'none';
    }
}

async function openRandomBucketSample(bucketId) {
    if (!currentSession || !currentProblemNumber || !bucketId) return;
    try {
        const response = await fetch(
            `${API_BASE}/problems/${currentSession.id}/${currentProblemNumber}/bucket/${encodeURIComponent(bucketId)}/sample`
        );
        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }
        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to load bucket sample');
        }

        captureSubjectiveFinalizeDraft(Number(currentProblemNumber));
        closeSubjectiveFinalizeDialog();
        currentProblem = payload;
        activeSubjectiveBucketFilter = bucketId;
        invalidateNextProblemPrefetch();
        await loadSubjectiveSettings(currentProblemNumber);
        const filter = document.getElementById('subjective-view-filter');
        if (filter) {
            renderSubjectiveBucketFilter();
            filter.value = bucketId;
        }
        addToHistory(currentProblem);
        displayCurrentProblem();
    } catch (error) {
        console.error('Failed to load bucket sample:', error);
        alert(error.message || 'Failed to load bucket sample');
    }
}

async function submitSubjectiveReopen(options = {}) {
    if (!currentSession || !currentProblemNumber) return;
    const targetProblemNumber = Number(currentProblemNumber);
    const mode = getCurrentSubjectiveSettings()?.grading_mode;
    const modeLabel = isTagMode(mode) ? 'tag' : 'subjective';

    const { openFinalizeDialog = false } = options;
    const confirmMessage = openFinalizeDialog
        ? `Adjust finalized scores for Problem ${targetProblemNumber}?\n\nThis keeps ${isTagMode(mode) ? 'tag assignments' : 'bucket assignments'}, clears current scores/feedback, and opens the scoring dialog.`
        : `Reopen ${modeLabel} scores for Problem ${targetProblemNumber}?\n\nThis will clear current scores/feedback and return responses to triaged state.`;

    if (!confirm(confirmMessage)) {
        return;
    }

    const reopenBtn = document.getElementById('subjective-reopen-btn');
    reopenBtn.disabled = true;
    reopenBtn.textContent = openFinalizeDialog ? 'Preparing...' : 'Reopening...';

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/subjective-reopen`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                problem_number: targetProblemNumber
            })
        });
        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }
        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to reopen subjective scores');
        }

        currentProblemNumber = targetProblemNumber;
        const problemSelect = document.getElementById('problem-select');
        if (problemSelect) {
            problemSelect.value = String(targetProblemNumber);
        }
        await loadSubjectiveSettings(targetProblemNumber, true);
        await updateOverallProgress();
        invalidateNextProblemPrefetch();
        await loadProblemOrMostRecent();
        if (openFinalizeDialog) {
            await openSubjectiveFinalizeDialog();
            showNotification(`Ready to rescore ${payload.reopened_count || 0} responses for Problem ${targetProblemNumber}.`);
        } else {
            showNotification(`Reopened ${payload.reopened_count || 0} responses for Problem ${targetProblemNumber}.`);
        }
    } catch (error) {
        console.error('Failed to reopen subjective scores:', error);
        alert(error.message || 'Failed to reopen subjective scores');
    } finally {
        updateSubjectiveFinalizeButton();
    }
}

function renderSubjectiveFinalizeRows(settings) {
    const summary = document.getElementById('subjective-finalize-summary');
    const rowsContainer = document.getElementById('subjective-finalize-rows');
    if (!summary || !rowsContainer) return [];

    const tagMode = isTagMode(settings?.grading_mode);
    const bucketUsage = settings?.bucket_usage || {};
    const activeBuckets = tagMode
        ? Object.entries(bucketUsage)
            .filter(([, count]) => Number(count || 0) > 0)
            .sort((a, b) => Number(b[1] || 0) - Number(a[1] || 0))
            .map(([bucket_id]) => ({
                id: bucket_id,
                label: formatTagSignatureLabel(bucket_id, settings),
                color: null
            }))
        : (settings?.buckets || []).filter((bucket) => Number(bucketUsage[bucket.id] || 0) > 0);
    const maxPoints = getCurrentProblemMaxPoints();

    summary.textContent = `Problem ${currentProblemNumber}: ${settings?.triaged_count || 0} triaged response(s), ${activeBuckets.length} active ${tagMode ? 'signature(s)' : 'bucket(s)'}, max points ${maxPoints}.`;
    rowsContainer.innerHTML = '';

    activeBuckets.forEach((bucket) => {
        const count = Number(bucketUsage[bucket.id] || 0);
        const row = document.createElement('div');
        row.className = 'subjective-finalize-row';
        row.dataset.bucketId = bucket.id;

        const label = document.createElement('div');
        label.style.paddingTop = '6px';
        label.innerHTML = `<strong>${bucket.label}</strong><div style="font-size: 12px; color: var(--gray-700);">${count} responses</div>`;
        const sampleBtn = document.createElement('button');
        sampleBtn.type = 'button';
        sampleBtn.className = 'btn btn-secondary btn-small';
        sampleBtn.style.marginTop = '6px';
        sampleBtn.textContent = 'View Sample';
        sampleBtn.onclick = async () => {
            await openRandomBucketSample(bucket.id);
        };
        label.appendChild(sampleBtn);

        const scoreInput = document.createElement('input');
        scoreInput.type = 'text';
        scoreInput.inputMode = 'decimal';
        scoreInput.placeholder = `Score (0-${maxPoints}) or -`;
        scoreInput.className = 'subjective-finalize-score';

        const feedbackInput = document.createElement('textarea');
        feedbackInput.rows = 2;
        feedbackInput.maxLength = 4000;
        feedbackInput.placeholder = 'Optional feedback applied to all responses in this bucket';
        feedbackInput.className = 'subjective-finalize-feedback';

        row.appendChild(label);
        row.appendChild(scoreInput);
        row.appendChild(feedbackInput);
        rowsContainer.appendChild(row);
    });

    return activeBuckets;
}

async function openSubjectiveFinalizeDialog() {
    const settings = await loadSubjectiveSettings(Number(currentProblemNumber), true);
    if (!settings || !isGroupingMode(settings.grading_mode)) {
        alert('Grouping mode is not enabled for this problem.');
        return;
    }

    const untriagedCount = Number(settings.untriaged_count || 0);
    if (untriagedCount > 0) {
        const noun = isTagMode(settings.grading_mode) ? 'tags' : 'buckets';
        alert(`Assign ${noun} to all responses before finalizing. ${untriagedCount} responses remain untriaged.`);
        return;
    }

    const activeBuckets = renderSubjectiveFinalizeRows(settings);
    if (activeBuckets.length === 0) {
        alert('No triaged responses remain to finalize for this problem.');
        return;
    }

    restoreSubjectiveFinalizeDraft(Number(currentProblemNumber));
    document.getElementById('subjective-finalize-dialog').style.display = 'flex';
}

function collectSubjectiveFinalizePayload() {
    const rows = [...document.querySelectorAll('#subjective-finalize-rows .subjective-finalize-row')];
    const maxPoints = getCurrentProblemMaxPoints();
    const settings = getCurrentSubjectiveSettings();
    const tagMode = isTagMode(settings?.grading_mode);

    const bucketScores = rows.map((row) => {
        const bucketId = row.dataset.bucketId;
        const bucketLabel = tagMode
            ? formatTagSignatureLabel(bucketId, settings)
            : bucketId;
        const scoreInput = row.querySelector('.subjective-finalize-score');
        const feedbackInput = row.querySelector('.subjective-finalize-feedback');
        const scoreText = (scoreInput?.value || '').trim();
        const isBlankScore = scoreText === '-';
        const score = parseFloat(scoreText);
        if (!scoreText || (!isBlankScore && Number.isNaN(score))) {
            throw new Error(`Enter a numeric score or '-' for "${bucketLabel}".`);
        }
        if (!isBlankScore && (score < 0 || score > maxPoints)) {
            throw new Error(`Score for "${bucketLabel}" must be between 0 and ${maxPoints}.`);
        }
        return {
            bucket_id: bucketId,
            score: isBlankScore ? '-' : score,
            feedback: (feedbackInput?.value || '').trim() || null
        };
    });

    return bucketScores;
}

async function submitSubjectiveFinalize() {
    if (!currentSession || !currentProblemNumber) return;
    const targetProblemNumber = Number(currentProblemNumber);
    const mode = getCurrentSubjectiveSettings()?.grading_mode;
    const modeLabel = isTagMode(mode) ? 'tag' : 'subjective';

    let bucketScores;
    try {
        bucketScores = collectSubjectiveFinalizePayload();
    } catch (error) {
        alert(error.message || 'Please fill all bucket scores.');
        return;
    }

    if (!confirm(`Apply ${modeLabel} scores for Problem ${targetProblemNumber}? This will mark all triaged responses as graded.`)) {
        return;
    }

    const confirmBtn = document.getElementById('subjective-finalize-confirm-btn');
    const originalText = confirmBtn.textContent;
    confirmBtn.disabled = true;
    confirmBtn.textContent = 'Applying...';

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/subjective-finalize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                problem_number: targetProblemNumber,
                bucket_scores: bucketScores
            })
        });

        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }

        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to finalize subjective scores');
        }

        clearSubjectiveFinalizeDraft(targetProblemNumber);
        closeSubjectiveFinalizeDialog({ preserveDraft: false });
        invalidateNextProblemPrefetch();
        await loadSubjectiveSettings(targetProblemNumber, true);
        await updateOverallProgress();
        updateSubjectiveFinalizeButton();
        await loadNextProblem();
        showNotification(`Finalized ${payload.graded_count || 0} responses for Problem ${targetProblemNumber}.`);
    } catch (error) {
        console.error('Failed to finalize subjective scores:', error);
        alert(error.message || 'Failed to finalize subjective scores');
    } finally {
        confirmBtn.disabled = false;
        confirmBtn.textContent = originalText;
    }
}

// Toggle student scores visibility
function toggleStudentScores() {
    const container = document.getElementById('student-scores-container');
    const toggle = document.getElementById('student-scores-toggle');

    if (container.style.display === 'none') {
        container.style.display = 'block';
        toggle.textContent = '▼';
    } else {
        container.style.display = 'none';
        toggle.textContent = '▶';
    }
}

async function removeSubmissionFromStats(submissionId, studentName, triggerButton) {
    if (!currentSession) return;

    const confirmed = confirm(
        `Remove ${studentName} from this grading session?\n\nThis deletes the exam and all graded problem data for that submission.`
    );
    if (!confirmed) {
        return;
    }

    if (triggerButton) {
        triggerButton.disabled = true;
        triggerButton.textContent = 'Removing...';
    }

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/submissions/${submissionId}`, {
            method: 'DELETE'
        });
        const payload = await response.json();

        if (!response.ok) {
            throw new Error(payload.detail || 'Failed to remove submission');
        }

        await loadStatistics();
        showNotification(`Removed ${studentName} from this session.`);
    } catch (error) {
        console.error('Failed to remove submission:', error);
        showNotification(error.message || 'Failed to remove submission.');
        if (triggerButton) {
            triggerButton.disabled = false;
            triggerButton.textContent = 'Remove';
        }
    }
}

function openStudentExamModal(submissionId, studentName) {
    if (!currentSession) return;

    studentExamModalTitle.textContent = `Full Exam Preview: ${studentName}`;
    studentExamLoading.style.display = 'block';
    studentExamFrame.style.display = 'none';
    studentExamFrame.onload = () => {
        studentExamLoading.style.display = 'none';
        studentExamFrame.style.display = 'block';
    };
    studentExamFrame.src = `${API_BASE}/sessions/${currentSession.id}/submissions/${submissionId}/exam-pdf`;
    studentExamModal.style.display = 'flex';
}

function openStudentFeedbackModal(submissionId, studentName) {
    if (!currentSession) return;

    studentFeedbackModalTitle.textContent = `Feedback Preview: ${studentName}`;
    studentFeedbackLoading.style.display = 'block';
    studentFeedbackFrame.style.display = 'none';
    studentFeedbackFrame.onload = () => {
        studentFeedbackLoading.style.display = 'none';
        studentFeedbackFrame.style.display = 'block';
    };
    studentFeedbackFrame.src = `${API_BASE}/finalize/${currentSession.id}/submissions/${submissionId}/feedback-preview`;
    studentFeedbackModal.style.display = 'flex';
}

function closeStudentExamModal() {
    studentExamModal.style.display = 'none';
    studentExamFrame.src = 'about:blank';
    studentExamFrame.style.display = 'none';
    studentExamLoading.style.display = 'block';
}

function closeStudentFeedbackModal() {
    studentFeedbackModal.style.display = 'none';
    studentFeedbackFrame.src = 'about:blank';
    studentFeedbackFrame.style.display = 'none';
    studentFeedbackLoading.style.display = 'block';
}

function normalizeStatsSection(section) {
    const raw = section === undefined || section === null ? '' : String(section).trim();
    return raw || 'all';
}

function buildStatsQuery(section) {
    const normalized = normalizeStatsSection(section);
    const params = new URLSearchParams();
    if (normalized !== 'all') {
        params.set('section', normalized);
    }
    return {
        normalized,
        suffix: params.toString() ? `?${params.toString()}` : '',
    };
}

async function fetchStatsBundle(section) {
    const { normalized, suffix } = buildStatsQuery(section);
    const [statsResponse, scoresResponse] = await Promise.all([
        fetch(`${API_BASE}/sessions/${currentSession.id}/stats${suffix}`),
        fetch(`${API_BASE}/sessions/${currentSession.id}/student-scores${suffix}`)
    ]);

    const stats = await statsResponse.json();
    const scoresData = await scoresResponse.json();

    return {
        section: normalized,
        stats,
        scoresData,
        availableSections: Array.isArray(scoresData.available_sections)
            ? Array.from(new Set(scoresData.available_sections.map(value => String(value).trim()).filter(Boolean)))
            : [],
    };
}

function summarizeStatsBundle(bundle) {
    const stats = bundle.stats || {};
    const scoresData = bundle.scoresData || {};
    const students = Array.isArray(scoresData.students) ? scoresData.students : [];
    const studentsWithGrades = students.filter(s => s.total_score !== null && s.graded_problems > 0);

    let summary = {
        studentCount: studentsWithGrades.length,
        totalSubmissions: stats.total_submissions ?? 0,
        totalProblems: stats.total_problems ?? 0,
        problemsGraded: stats.problems_graded ?? 0,
        progressPercentage: stats.progress_percentage ?? 0,
        rawAvg: null,
        rawStddev: null,
        rawMin: null,
        rawMax: null,
        normAvg: null,
        normStddev: null,
        blankRate: null,
        blankStddev: null,
    };

    if (studentsWithGrades.length === 0) {
        return summary;
    }

    const rawScores = studentsWithGrades.map(s => s.total_score);
    const rawMin = Math.min(...rawScores);
    const rawMax = Math.max(...rawScores);
    const rawAvg = rawScores.reduce((sum, score) => sum + score, 0) / rawScores.length;
    const rawVariance = rawScores.reduce((sum, score) => sum + Math.pow(score - rawAvg, 2), 0) / rawScores.length;
    const rawStddev = Math.sqrt(rawVariance);

    const normalizedScores = studentsWithGrades.map(student => {
        const problemsGraded = student.graded_problems;
        let maxPossibleForStudent = 0;
        const gradedProblemStats = (stats.problem_stats || []).slice(0, problemsGraded);
        gradedProblemStats.forEach(ps => {
            maxPossibleForStudent += (ps.max_points ?? 8);
        });
        return maxPossibleForStudent > 0 ? (student.total_score / maxPossibleForStudent) * 100 : 0;
    });
    const normAvg = normalizedScores.reduce((sum, score) => sum + score, 0) / normalizedScores.length;
    const normVariance = normalizedScores.reduce((sum, score) => sum + Math.pow(score - normAvg, 2), 0) / normalizedScores.length;
    const normStddev = Math.sqrt(normVariance);

    const totalBlankProblems = (stats.problem_stats || []).reduce((sum, ps) => sum + (ps.num_blank || 0), 0);
    const totalGradedProblems = (stats.problem_stats || []).reduce((sum, ps) => sum + (ps.num_graded || 0), 0);
    const blankRate = totalGradedProblems > 0 ? (totalBlankProblems / totalGradedProblems) * 100 : null;
    const problemBlankPcts = (stats.problem_stats || [])
        .filter(ps => ps.num_graded > 0)
        .map(ps => ((ps.num_blank || 0) / ps.num_graded) * 100);
    const blankStddev = problemBlankPcts.length > 1
        ? Math.sqrt(problemBlankPcts.reduce((sum, pct) => sum + Math.pow(pct - (blankRate || 0), 2), 0) / problemBlankPcts.length)
        : 0;

    summary.rawMin = rawMin;
    summary.rawMax = rawMax;
    summary.rawAvg = rawAvg;
    summary.rawStddev = rawStddev;
    summary.normAvg = normAvg;
    summary.normStddev = normStddev;
    summary.blankRate = blankRate;
    summary.blankStddev = blankStddev;
    return summary;
}

function formatStatValue(value, digits = 2) {
    return value === null || value === undefined ? 'N/A' : Number(value).toFixed(digits);
}

function formatSignedDelta(value, digits = 2) {
    if (value === null || value === undefined) {
        return 'N/A';
    }
    const rounded = Number(value).toFixed(digits);
    return Number(value) >= 0 ? `+${rounded}` : rounded;
}

function buildComparisonSummaryTable(leftBundle, rightBundle, leftSummary, rightSummary) {
    const leftLabel = escapeHtml(leftBundle.section === 'all' ? 'All sections' : leftBundle.section);
    const rightLabel = escapeHtml(rightBundle.section === 'all' ? 'All sections' : rightBundle.section);
    const deltaValue = (leftValue, rightValue) => (
        leftValue === null || leftValue === undefined || rightValue === null || rightValue === undefined
            ? null
            : rightValue - leftValue
    );

    const rows = [
        ['Students with grades', leftSummary.studentCount, rightSummary.studentCount, deltaValue(leftSummary.studentCount, rightSummary.studentCount), 0],
        ['Total submissions', leftSummary.totalSubmissions, rightSummary.totalSubmissions, deltaValue(leftSummary.totalSubmissions, rightSummary.totalSubmissions), 0],
        ['Problems graded', `${leftSummary.problemsGraded} / ${leftSummary.totalProblems}`, `${rightSummary.problemsGraded} / ${rightSummary.totalProblems}`, deltaValue(leftSummary.problemsGraded, rightSummary.problemsGraded), 0],
        ['Overall progress', leftSummary.progressPercentage, rightSummary.progressPercentage, deltaValue(leftSummary.progressPercentage, rightSummary.progressPercentage), 1],
        ['Average score', leftSummary.rawAvg, rightSummary.rawAvg, deltaValue(leftSummary.rawAvg, rightSummary.rawAvg), 2],
        ['Normalized average', leftSummary.normAvg, rightSummary.normAvg, deltaValue(leftSummary.normAvg, rightSummary.normAvg), 1],
        ['Blank rate', leftSummary.blankRate, rightSummary.blankRate, deltaValue(leftSummary.blankRate, rightSummary.blankRate), 1],
    ];

    return `
        <table class="student-scores-table" style="margin-bottom: 20px;">
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>${leftLabel}</th>
                    <th>${rightLabel}</th>
                    <th>Delta</th>
                </tr>
            </thead>
            <tbody>
                ${rows.map(([label, leftValue, rightValue, deltaValue, digits]) => `
                    <tr>
                        <td><strong>${escapeHtml(label)}</strong></td>
                        <td>${label === 'Problems graded' ? escapeHtml(leftValue) : formatStatValue(leftValue, digits)}</td>
                        <td>${label === 'Problems graded' ? escapeHtml(rightValue) : formatStatValue(rightValue, digits)}</td>
                        <td>${label === 'Problems graded' ? formatSignedDelta(deltaValue, 0) : formatSignedDelta(deltaValue, digits)}</td>
                    </tr>
                `).join('')}
            </tbody>
        </table>
    `;
}

function normalizeProblemComparisonSortValue(value) {
    if (value === null || value === undefined || value === '') {
        return null;
    }
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
}

function compareProblemComparisonValues(aValue, bValue, direction = 'asc') {
    const ascending = direction !== 'desc';
    const aNull = aValue === null || aValue === undefined;
    const bNull = bValue === null || bValue === undefined;
    if (aNull && bNull) return 0;
    if (aNull) return 1;
    if (bNull) return -1;
    return ascending ? (aValue - bValue) : (bValue - aValue);
}

function isNumericComparisonValue(value) {
    return value !== null && value !== undefined && Number.isFinite(Number(value));
}

function clamp01(value) {
    return Math.max(0, Math.min(1, value));
}

function getComparisonHeatmapRange(values) {
    const numericValues = values.filter(isNumericComparisonValue).map(Number);
    if (numericValues.length === 0) {
        return null;
    }
    return {
        min: Math.min(...numericValues),
        max: Math.max(...numericValues),
    };
}

function getComparisonHeatmapColor(score) {
    const clamped = clamp01(score);
    const hue = 24 + (166 - 24) * clamped;
    const saturation = 54;
    const lightness = 94 - (18 * clamped);
    return `hsl(${hue.toFixed(0)} ${saturation}% ${lightness.toFixed(0)}%)`;
}

function getComparisonHeatmapStyle(value, range, higherIsBetter = true) {
    if (!isNumericComparisonValue(value)) {
        return 'background-color: #f3f4f6;';
    }

    const numericValue = Number(value);
    if (!range || range.max === range.min) {
        return `background-color: ${getComparisonHeatmapColor(0.5)};`;
    }

    const t = (numericValue - range.min) / (range.max - range.min);
    const score = higherIsBetter ? t : 1 - t;
    return `background-color: ${getComparisonHeatmapColor(score)};`;
}

function getProblemComparisonSortIndicator(column) {
    if (statsProblemComparisonSortColumn !== column) {
        return '';
    }
    return statsProblemComparisonSortDirection === 'asc' ? ' ▲' : ' ▼';
}

function sortProblemComparisonTable(column) {
    if (statsProblemComparisonSortColumn === column) {
        statsProblemComparisonSortDirection = statsProblemComparisonSortDirection === 'asc' ? 'desc' : 'asc';
    } else {
        statsProblemComparisonSortColumn = column;
        statsProblemComparisonSortDirection = 'asc';
    }

    void loadStatistics(statsSectionFilter);
}

function bindProblemComparisonSortControls() {
    if (problemComparisonSortListenerBound) {
        return;
    }

    document.addEventListener('click', (event) => {
        const header = event.target.closest('#problem-comparison-table th[data-sort]');
        if (!header) {
            return;
        }
        const column = header.dataset.sort;
        if (column) {
            sortProblemComparisonTable(column);
        }
    }, true);

    problemComparisonSortListenerBound = true;
}

function buildProblemComparisonTable(leftBundle, rightBundle) {
    const leftStats = Array.isArray(leftBundle.stats.problem_stats) ? leftBundle.stats.problem_stats : [];
    const rightStats = Array.isArray(rightBundle.stats.problem_stats) ? rightBundle.stats.problem_stats : [];
    const rightByProblem = new Map(rightStats.map(ps => [ps.problem_number, ps]));
    const problemNumbers = Array.from(new Set([
        ...leftStats.map(ps => ps.problem_number),
        ...rightStats.map(ps => ps.problem_number),
    ])).sort((a, b) => a - b);

    const leftLabel = leftBundle.section === 'all' ? 'All sections' : leftBundle.section;
    const rightLabel = rightBundle.section === 'all' ? 'All sections' : rightBundle.section;
    const deltaValue = (leftValue, rightValue) => (
        leftValue === null || leftValue === undefined || rightValue === null || rightValue === undefined
            ? null
            : rightValue - leftValue
    );

    const rows = problemNumbers.map((problemNumber) => {
        const leftPs = leftStats.find(ps => ps.problem_number === problemNumber) || {};
        const rightPs = rightByProblem.get(problemNumber) || {};
        const leftAvg = leftPs.avg_score ?? null;
        const rightAvg = rightPs.avg_score ?? null;
        const leftNormalized = leftPs.mean_normalized ?? null;
        const rightNormalized = rightPs.mean_normalized ?? null;
        const leftBlank = leftPs.pct_blank ?? null;
        const rightBlank = rightPs.pct_blank ?? null;
        const leftTotal = leftPs.num_total ?? 0;
        const rightTotal = rightPs.num_total ?? 0;
        const avgDelta = deltaValue(leftAvg, rightAvg);
        const normDelta = deltaValue(leftNormalized, rightNormalized);
        const blankDelta = deltaValue(leftBlank, rightBlank);

        return {
            problemNumber,
            leftAvg,
            rightAvg,
            leftNormalized,
            rightNormalized,
            avgDelta,
            normDelta,
            leftBlank,
            rightBlank,
            blankDelta,
            leftTotal,
            rightTotal,
        };
    });

    const heatmapRanges = {
        leftAvg: getComparisonHeatmapRange(rows.map(row => row.leftAvg)),
        rightAvg: getComparisonHeatmapRange(rows.map(row => row.rightAvg)),
        leftNormalized: getComparisonHeatmapRange(rows.map(row => row.leftNormalized)),
        rightNormalized: getComparisonHeatmapRange(rows.map(row => row.rightNormalized)),
        avgDelta: getComparisonHeatmapRange(rows.map(row => row.avgDelta)),
        normDelta: getComparisonHeatmapRange(rows.map(row => row.normDelta)),
        leftBlank: getComparisonHeatmapRange(rows.map(row => row.leftBlank)),
        rightBlank: getComparisonHeatmapRange(rows.map(row => row.rightBlank)),
        blankDelta: getComparisonHeatmapRange(rows.map(row => row.blankDelta)),
    };

    rows.sort((a, b) => {
        const sortColumn = statsProblemComparisonSortColumn;
        const sortDirection = statsProblemComparisonSortDirection;
        let aValue;
        let bValue;

        switch (sortColumn) {
            case 'left_avg':
                aValue = a.leftAvg;
                bValue = b.leftAvg;
                break;
            case 'right_avg':
                aValue = a.rightAvg;
                bValue = b.rightAvg;
                break;
            case 'left_normalized':
                aValue = a.leftNormalized;
                bValue = b.leftNormalized;
                break;
            case 'right_normalized':
                aValue = a.rightNormalized;
                bValue = b.rightNormalized;
                break;
            case 'avg_delta':
                aValue = a.avgDelta;
                bValue = b.avgDelta;
                break;
            case 'norm_delta':
                aValue = a.normDelta;
                bValue = b.normDelta;
                break;
            case 'left_blank':
                aValue = a.leftBlank;
                bValue = b.leftBlank;
                break;
            case 'right_blank':
                aValue = a.rightBlank;
                bValue = b.rightBlank;
                break;
            case 'blank_delta':
                aValue = a.blankDelta;
                bValue = b.blankDelta;
                break;
            case 'problem':
            default:
                aValue = a.problemNumber;
                bValue = b.problemNumber;
                break;
        }

        let comparison = compareProblemComparisonValues(aValue, bValue, sortDirection);
        if (comparison !== 0) {
            return comparison;
        }
        return compareProblemComparisonValues(a.problemNumber, b.problemNumber, 'asc');
    });

    const formatPct = (value) => value === null || value === undefined ? 'N/A' : `${Number(value).toFixed(1)}%`;
    const formatScore = (value) => value === null || value === undefined ? 'N/A' : Number(value).toFixed(2);

    return `
        <h3 style="margin-top: 24px;">Per-Problem Comparison</h3>
        <table class="student-scores-table" id="problem-comparison-table">
            <thead>
                <tr>
                    <th class="sortable" data-sort="problem" onclick="sortProblemComparisonTable('problem')" title="Click to sort by problem number">
                        Problem <span class="sort-indicator">${getProblemComparisonSortIndicator('problem')}</span>
                    </th>
                    <th class="sortable" data-sort="left_avg" onclick="sortProblemComparisonTable('left_avg')" title="Click to sort by ${escapeHtml(leftLabel)} average">
                        ${escapeHtml(leftLabel)} Avg <span class="sort-indicator">${getProblemComparisonSortIndicator('left_avg')}</span>
                    </th>
                    <th class="sortable" data-sort="right_avg" onclick="sortProblemComparisonTable('right_avg')" title="Click to sort by ${escapeHtml(rightLabel)} average">
                        ${escapeHtml(rightLabel)} Avg <span class="sort-indicator">${getProblemComparisonSortIndicator('right_avg')}</span>
                    </th>
                    <th class="sortable" data-sort="avg_delta" onclick="sortProblemComparisonTable('avg_delta')" title="Click to sort by average delta">
                        Avg Delta <span class="sort-indicator">${getProblemComparisonSortIndicator('avg_delta')}</span>
                    </th>
                    <th class="sortable" data-sort="left_normalized" onclick="sortProblemComparisonTable('left_normalized')" title="Click to sort by ${escapeHtml(leftLabel)} normalized score">
                        ${escapeHtml(leftLabel)} Norm <span class="sort-indicator">${getProblemComparisonSortIndicator('left_normalized')}</span>
                    </th>
                    <th class="sortable" data-sort="right_normalized" onclick="sortProblemComparisonTable('right_normalized')" title="Click to sort by ${escapeHtml(rightLabel)} normalized score">
                        ${escapeHtml(rightLabel)} Norm <span class="sort-indicator">${getProblemComparisonSortIndicator('right_normalized')}</span>
                    </th>
                    <th class="sortable" data-sort="norm_delta" onclick="sortProblemComparisonTable('norm_delta')" title="Click to sort by normalized delta">
                        Norm Delta <span class="sort-indicator">${getProblemComparisonSortIndicator('norm_delta')}</span>
                    </th>
                    <th class="sortable" data-sort="left_blank" onclick="sortProblemComparisonTable('left_blank')" title="Click to sort by ${escapeHtml(leftLabel)} blank rate">
                        ${escapeHtml(leftLabel)} Blank <span class="sort-indicator">${getProblemComparisonSortIndicator('left_blank')}</span>
                    </th>
                    <th class="sortable" data-sort="right_blank" onclick="sortProblemComparisonTable('right_blank')" title="Click to sort by ${escapeHtml(rightLabel)} blank rate">
                        ${escapeHtml(rightLabel)} Blank <span class="sort-indicator">${getProblemComparisonSortIndicator('right_blank')}</span>
                    </th>
                    <th class="sortable" data-sort="blank_delta" onclick="sortProblemComparisonTable('blank_delta')" title="Click to sort by blank-rate delta">
                        Blank Delta <span class="sort-indicator">${getProblemComparisonSortIndicator('blank_delta')}</span>
                    </th>
                </tr>
            </thead>
            <tbody id="problem-comparison-tbody">
                ${rows.map((row) => `
                    <tr style="cursor: pointer;"
                        data-problem-number="${row.problemNumber}"
                        data-left-avg="${row.leftAvg ?? ''}"
                        data-right-avg="${row.rightAvg ?? ''}"
                        data-avg-delta="${row.avgDelta ?? ''}"
                        data-left-normalized="${row.leftNormalized ?? ''}"
                        data-right-normalized="${row.rightNormalized ?? ''}"
                        data-norm-delta="${row.normDelta ?? ''}"
                        data-left-blank="${row.leftBlank ?? ''}"
                        data-right-blank="${row.rightBlank ?? ''}"
                        data-blank-delta="${row.blankDelta ?? ''}"
                        onclick="reviewProblemFromStats(${row.problemNumber})">
                        <td><strong>Problem ${row.problemNumber}</strong></td>
                        <td style="${getComparisonHeatmapStyle(row.leftAvg, heatmapRanges.leftAvg, true)}">${formatScore(row.leftAvg)}</td>
                        <td style="${getComparisonHeatmapStyle(row.rightAvg, heatmapRanges.rightAvg, true)}">${formatScore(row.rightAvg)}</td>
                        <td style="${getComparisonHeatmapStyle(row.avgDelta, heatmapRanges.avgDelta, true)}">${formatSignedDelta(row.avgDelta, 2)}</td>
                        <td style="${getComparisonHeatmapStyle(row.leftNormalized, heatmapRanges.leftNormalized, true)}">${formatScore(row.leftNormalized, 3)}</td>
                        <td style="${getComparisonHeatmapStyle(row.rightNormalized, heatmapRanges.rightNormalized, true)}">${formatScore(row.rightNormalized, 3)}</td>
                        <td style="${getComparisonHeatmapStyle(row.normDelta, heatmapRanges.normDelta, true)}">${formatSignedDelta(row.normDelta, 3)}</td>
                        <td style="${getComparisonHeatmapStyle(row.leftBlank, heatmapRanges.leftBlank, false)}">${formatPct(row.leftBlank)}</td>
                        <td style="${getComparisonHeatmapStyle(row.rightBlank, heatmapRanges.rightBlank, false)}">${formatPct(row.rightBlank)}</td>
                        <td style="${getComparisonHeatmapStyle(row.blankDelta, heatmapRanges.blankDelta, false)}">${formatSignedDelta(row.blankDelta, 1)}</td>
                    </tr>
                `).join('')}
            </tbody>
        </table>
    `;
}

function buildComparisonControlsHtml() {
    if (statsAvailableSections.length === 0) {
        return `
            <div style="margin: 0 0 16px 0; padding: 12px 14px; background: #fff7ed; border: 1px solid #fdba74; border-radius: 8px; color: #9a3412;">
                <div style="font-weight: 600; margin-bottom: 6px;">Section comparison is not available yet</div>
                <div style="font-size: 13px; line-height: 1.4; margin-bottom: 10px;">
                    This session does not currently have cached section labels. If Canvas is available, you can fetch them now.
                </div>
                <button id="refresh-stats-sections-btn" class="btn btn-secondary btn-small" type="button">
                    Refresh sections from Canvas
                </button>
            </div>
        `;
    }

    if (statsAvailableSections.length === 1) {
        return `
            <div style="margin: 0 0 16px 0; padding: 12px 14px; background: #eff6ff; border: 1px solid #93c5fd; border-radius: 8px; color: #1d4ed8;">
                <div style="font-weight: 600; margin-bottom: 6px;">Only one section is available</div>
                <div style="font-size: 13px; line-height: 1.4; margin-bottom: 10px;">
                    Comparison needs at least two section labels. You can still filter the stats to this section, and you can try refreshing from Canvas if you expected more sections.
                </div>
                <button id="refresh-stats-sections-btn" class="btn btn-secondary btn-small" type="button">
                    Refresh sections from Canvas
                </button>
            </div>
        `;
    }

    const compareSectionOptions = ['all', ...statsAvailableSections];
    const compareSectionValid = compareSectionOptions.includes(statsCompareSectionFilter)
        ? statsCompareSectionFilter
        : 'all';

    return `
        <div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 0 0 16px 0; padding: 12px 14px; background: var(--gray-50); border: 1px solid var(--gray-200); border-radius: 8px;">
            <label for="stats-section-filter" style="font-size: 14px; font-weight: 600; color: var(--gray-700);">
                Section
            </label>
            <select id="stats-section-filter" style="min-width: 180px; padding: 8px; border-radius: 4px; border: 1px solid var(--gray-300);">
                <option value="all" ${statsSectionFilter === 'all' ? 'selected' : ''}>All sections</option>
                ${statsAvailableSections.map((section) => `
                    <option value="${escapeHtml(section)}" ${statsSectionFilter === section ? 'selected' : ''}>
                        ${escapeHtml(section)}
                    </option>
                `).join('')}
            </select>
            <label style="display: flex; align-items: center; gap: 8px; font-size: 14px; cursor: pointer; color: var(--gray-700);">
                <input type="checkbox" id="stats-compare-toggle" ${statsCompareMode ? 'checked' : ''}>
                Compare sections
            </label>
            <div id="stats-compare-controls" style="display: ${statsCompareMode ? 'flex' : 'none'}; flex-wrap: wrap; gap: 10px; align-items: center;">
                <span style="font-size: 13px; color: var(--gray-600);">Against</span>
                <select id="stats-compare-section-filter" style="min-width: 180px; padding: 8px; border-radius: 4px; border: 1px solid var(--gray-300);">
                    <option value="all" ${compareSectionValid === 'all' ? 'selected' : ''}>All sections</option>
                    ${statsAvailableSections.map((section) => `
                        <option value="${escapeHtml(section)}" ${compareSectionValid === section ? 'selected' : ''}>
                            ${escapeHtml(section)}
                        </option>
                    `).join('')}
                </select>
            </div>
            <div style="font-size: 13px; color: var(--gray-600);">
                Viewing: <strong>${escapeHtml(statsSectionFilter === 'all' ? 'All sections' : statsSectionFilter)}</strong>
            </div>
        </div>
    `;
}

async function refreshStatsSectionsFromCanvas() {
    if (!currentSession) return;

    const button = document.getElementById('refresh-stats-sections-btn');
    if (button) {
        button.disabled = true;
        button.textContent = 'Refreshing...';
    }

    try {
        const response = await fetch(`${API_BASE}/matching/${currentSession.id}/students?reveal_names=false`);
        if (!response.ok) {
            let message = '';
            try {
                message = (await response.json()).detail || '';
            } catch {
                // Fall back to the generic message below.
            }
            throw new Error(message || `Failed to refresh section roster (HTTP ${response.status})`);
        }

        statsLoadedSessionId = null;
        await loadStatistics(statsSectionFilter);
    } catch (error) {
        console.error('Failed to refresh section roster:', error);
        alert(`Could not refresh sections from Canvas: ${error.message}`);
    } finally {
        if (button) {
            button.disabled = false;
            button.textContent = 'Refresh sections from Canvas';
        }
    }
}

// Load statistics
function renderAiBlankEstimate(stats) {
    const remaining = Math.max(0, stats.num_total - stats.num_graded);
    const overall = stats.num_ai_analyzed && stats.pct_ai_blank != null
        ? `${stats.pct_ai_blank.toFixed(1)}%` : 'N/A';
    const ungraded = remaining && stats.num_ai_analyzed_remaining && stats.pct_ai_blank_remaining != null
        ? `${stats.pct_ai_blank_remaining.toFixed(1)}%` : 'N/A';
    const unknown = Math.max(0, stats.num_total - (stats.num_ai_analyzed || 0));
    const unknownRemaining = Math.max(0, remaining - (stats.num_ai_analyzed_remaining || 0));
    const detail = `AI blank percentage overall (percentage among ungraded responses). ${unknown} responses overall and ${unknownRemaining} ungraded responses still without AI analysis.` +
        (remaining ? '' : ' No responses left to grade.');
    return `<span title="${detail}"><strong>${overall}</strong> (${ungraded})</span>`;
}

async function loadStatistics(sectionFilter) {
    void loadFeedbackFormat();
    try {
        const sessionId = Number(currentSession.id);
        if (statsLoadedSessionId !== sessionId) {
            statsLoadedSessionId = sessionId;
            statsSectionFilter = 'all';
            statsAvailableSections = [];
            statsCompareMode = false;
            statsCompareSectionFilter = 'all';
        }

        const requestedSectionFilter = sectionFilter === undefined ? statsSectionFilter : sectionFilter;
        const normalizedSectionFilter = requestedSectionFilter && requestedSectionFilter !== 'all'
            ? requestedSectionFilter
            : 'all';
        const primaryBundle = await fetchStatsBundle(normalizedSectionFilter);
        const stats = primaryBundle.stats;
        const scoresData = primaryBundle.scoresData;
        const container = document.getElementById('stats-container');

        statsAvailableSections = primaryBundle.availableSections;

        if (
            normalizedSectionFilter !== 'all' &&
            statsAvailableSections.length > 0 &&
            !statsAvailableSections.includes(normalizedSectionFilter)
        ) {
            statsSectionFilter = 'all';
            return loadStatistics('all');
        }

        statsSectionFilter = normalizedSectionFilter;
        const activeSectionLabel = statsSectionFilter === 'all' ? 'All sections' : statsSectionFilter;
        let sectionFilterHtml = buildComparisonControlsHtml();
        const bindStatsControls = () => {
            const sectionFilterSelect = document.getElementById('stats-section-filter');
            if (sectionFilterSelect) {
                sectionFilterSelect.addEventListener('change', () => {
                    statsSectionFilter = sectionFilterSelect.value || 'all';
                    loadStatistics(statsSectionFilter);
                });
            }

            const compareToggle = document.getElementById('stats-compare-toggle');
            if (compareToggle) {
                compareToggle.addEventListener('change', () => {
                    statsCompareMode = compareToggle.checked;
                    loadStatistics(statsSectionFilter);
                });
            }

            const compareSectionSelect = document.getElementById('stats-compare-section-filter');
            if (compareSectionSelect) {
                compareSectionSelect.addEventListener('change', () => {
                    statsCompareSectionFilter = compareSectionSelect.value || 'all';
                    loadStatistics(statsSectionFilter);
                });
            }

            const sectionRefreshButton = document.getElementById('refresh-stats-sections-btn');
            if (sectionRefreshButton) {
                sectionRefreshButton.addEventListener('click', refreshStatsSectionsFromCanvas);
            }
        };

        if (statsCompareMode && statsAvailableSections.length > 1) {
            let compareSection = normalizeStatsSection(statsCompareSectionFilter);
            if (compareSection === statsSectionFilter || (compareSection !== 'all' && !statsAvailableSections.includes(compareSection))) {
                compareSection = statsSectionFilter === 'all'
                    ? statsAvailableSections[0]
                    : (statsAvailableSections.find(section => section !== statsSectionFilter) || 'all');
            }
            statsCompareSectionFilter = compareSection;
            sectionFilterHtml = buildComparisonControlsHtml();

            const compareBundle = await fetchStatsBundle(compareSection);
            const compareLeftSummary = summarizeStatsBundle(primaryBundle);
            const compareRightSummary = summarizeStatsBundle(compareBundle);
            const compareLeftLabel = statsSectionFilter === 'all' ? 'All sections' : statsSectionFilter;
            const compareRightLabel = compareSection === 'all' ? 'All sections' : compareSection;

            container.innerHTML = sectionFilterHtml + `
                <h3>Section Comparison</h3>
                <p style="margin-top: 0; color: var(--gray-700);">
                    Comparing <strong>${escapeHtml(compareLeftLabel)}</strong> and <strong>${escapeHtml(compareRightLabel)}</strong>.
                </p>
                ${buildComparisonSummaryTable(primaryBundle, compareBundle, compareLeftSummary, compareRightSummary)}
                ${buildProblemComparisonTable(primaryBundle, compareBundle)}
                <div style="margin-top: 20px; padding: 12px 14px; background: var(--gray-50); border: 1px solid var(--gray-200); border-radius: 8px; color: var(--gray-700); font-size: 13px;">
                    Switch off compare mode to return to the single-section student table view.
                </div>
            `; 
            bindStatsControls();
            lastSessionStats = primaryBundle.stats;
            statsLoadedSessionId = sessionId;
            return;
        }

        // Calculate overall statistics based on what's been graded so far
        let examStatsHtml = '';
        const studentsWithGrades = scoresData.students.filter(s => s.total_score !== null && s.graded_problems > 0);

        if (studentsWithGrades.length > 0) {
            const rawScores = studentsWithGrades.map(s => s.total_score);
            const rawMin = Math.min(...rawScores);
            const rawMax = Math.max(...rawScores);
            const rawAvg = rawScores.reduce((sum, s) => sum + s, 0) / rawScores.length;

            const rawVariance = rawScores.reduce((sum, s) => sum + Math.pow(s - rawAvg, 2), 0) / rawScores.length;
            const rawStddev = Math.sqrt(rawVariance);

            const normalizedScores = studentsWithGrades.map(s => {
                const problemsGraded = s.graded_problems;
                let maxPossibleForStudent = 0;
                const gradedProblemStats = stats.problem_stats.slice(0, problemsGraded);
                gradedProblemStats.forEach(ps => {
                    maxPossibleForStudent += (ps.max_points ?? 8);
                });
                return maxPossibleForStudent > 0 ? (s.total_score / maxPossibleForStudent) * 100 : 0;
            });

            const normAvg = normalizedScores.reduce((sum, s) => sum + s, 0) / normalizedScores.length;
            const normVariance = normalizedScores.reduce((sum, s) => sum + Math.pow(s - normAvg, 2), 0) / normalizedScores.length;
            const normStddev = Math.sqrt(normVariance);

            const canvasPercentage = rawAvg;

            const totalBlankProblems = stats.problem_stats.reduce((sum, ps) => sum + (ps.num_blank || 0), 0);
            const totalGradedProblems = stats.problem_stats.reduce((sum, ps) => sum + ps.num_graded, 0);
            const avgBlankPct = totalGradedProblems > 0 ? (totalBlankProblems / totalGradedProblems) * 100 : 0;

            const problemBlankPcts = stats.problem_stats
                .filter(ps => ps.num_graded > 0)
                .map(ps => ((ps.num_blank || 0) / ps.num_graded) * 100);
            const blankPctStddev = problemBlankPcts.length > 1
                ? Math.sqrt(problemBlankPcts.reduce((sum, pct) => sum + Math.pow(pct - avgBlankPct, 2), 0) / problemBlankPcts.length)
                : 0;

            examStatsHtml = `
                <h3>Overall Progress Statistics <small style="font-size: 14px; font-weight: normal; color: var(--gray-600);">(${studentsWithGrades.length} students with grades, based on problems graded so far)</small></h3>
                <div class="overall-stats" style="margin-bottom: 30px;">
                    <div class="stat-card">
                        <h3>Average Score</h3>
                        <div class="value">${rawAvg.toFixed(2)} pts</div>
                        <div style="font-size: 14px; color: var(--gray-600); margin-top: 5px;">±${rawStddev.toFixed(2)} pts</div>
                    </div>
                    <div class="stat-card">
                        <h3>Canvas Grade</h3>
                        <div class="value">${canvasPercentage.toFixed(1)}%</div>
                        <div style="font-size: 14px; color: var(--gray-600); margin-top: 5px;">(out of 100)</div>
                    </div>
                    <div class="stat-card">
                        <h3>Normalized Average</h3>
                        <div class="value">${normAvg.toFixed(1)}%</div>
                        <div style="font-size: 14px; color: var(--gray-600); margin-top: 5px;">±${normStddev.toFixed(1)}%</div>
                    </div>
                    <div class="stat-card">
                        <h3>Score Range</h3>
                        <div class="value">${rawMin.toFixed(2)} - ${rawMax.toFixed(2)}</div>
                        <div style="font-size: 14px; color: var(--gray-600); margin-top: 5px;">Min to Max</div>
                    </div>
                    <div class="stat-card">
                        <h3>Blank Rate</h3>
                        <div class="value">${avgBlankPct.toFixed(1)}%</div>
                        <div style="font-size: 14px; color: var(--gray-600); margin-top: 5px;">±${blankPctStddev.toFixed(1)}%</div>
                    </div>
                </div>
            `;
        }

        container.innerHTML = sectionFilterHtml + examStatsHtml + `
            <h3>Grading Progress</h3>
            <div class="overall-stats">
                <div class="stat-card">
                    <h3>Total Submissions</h3>
                    <div class="value">${stats.total_submissions}</div>
                </div>
                <div class="stat-card">
                    <h3>Problems Graded</h3>
                    <div class="value">${stats.problems_graded} / ${stats.total_problems}</div>
                </div>
                <div class="stat-card">
                    <h3>Overall Progress</h3>
                    <div class="value">${stats.progress_percentage.toFixed(1)}%</div>
                    <div class="progress-bar-container">
                        <div class="progress-bar-fill" style="width: ${stats.progress_percentage}%"></div>
                    </div>
                </div>
                <div class="stat-card" title="Based on saved AI blank detection for ungraded responses. ${Math.max(0, stats.problems_remaining - (stats.num_ai_analyzed_remaining || 0))} responses still without AI analysis.">
                    <h3>Estimated blanks remaining</h3>
                    <div class="value">${stats.pct_ai_blank_remaining == null ? 'N/A' : stats.pct_ai_blank_remaining.toFixed(1) + '%'}</div>
                    <div style="font-size: 14px; margin-top: 5px;">${stats.num_ai_blank_remaining || 0}/${stats.problems_remaining}</div>
                </div>
            </div>
        `;

        // Add per-problem stats
        if (stats.problem_stats.length > 0) {
            container.innerHTML += '<h3 style="margin-top: 30px;">Per-Problem Statistics <small style="font-size: 14px; font-weight: normal; color: var(--gray-600);">(click a card to open in grading)</small></h3>';
            const problemStatsHtml = stats.problem_stats.map(ps => {
                const problemProgress = ps.num_total > 0 ? (ps.num_graded / ps.num_total * 100) : 0;
                const avgText = ps.avg_score !== null && ps.avg_score !== undefined ? ps.avg_score.toFixed(2) : 'N/A';
                const minText = ps.min_score !== null && ps.min_score !== undefined ? ps.min_score.toFixed(2) : 'N/A';
                const maxText = ps.max_score !== null && ps.max_score !== undefined ? ps.max_score.toFixed(2) : 'N/A';
                const medianText = ps.median_score !== null && ps.median_score !== undefined ? ps.median_score.toFixed(2) : 'N/A';
                const meanPlusMinusText = (ps.avg_score !== null && ps.avg_score !== undefined && ps.stddev_score !== null && ps.stddev_score !== undefined)
                    ? `${ps.avg_score.toFixed(2)} ± ${ps.stddev_score.toFixed(2)}`
                    : 'N/A';
                const meanNormPlusMinusText = (ps.mean_normalized !== null && ps.mean_normalized !== undefined && ps.stddev_normalized !== null && ps.stddev_normalized !== undefined)
                    ? `${(ps.mean_normalized * 100).toFixed(1)}% ± ${(ps.stddev_normalized * 100).toFixed(1)}%`
                    : 'N/A';
                const maxPointsText = ps.max_points !== null && ps.max_points !== undefined ? ps.max_points.toFixed(1) : 'N/A';

                let pctBlankDisplay;
                const hasHighSkipRate = ps.pct_blank !== null && ps.pct_blank !== undefined && ps.pct_blank > 25;
                if (ps.pct_blank !== null && ps.pct_blank !== undefined) {
                    const blankValue = ps.pct_blank.toFixed(1) + '%';
                    if (hasHighSkipRate) {
                        pctBlankDisplay = `<div style="color: var(--gray-600); font-size: 12px; margin-bottom: 2px;">Blank %</div><div class="blank-pct-highlight">${blankValue}</div>`;
                    } else {
                        pctBlankDisplay = `<div style="color: var(--gray-600); font-size: 12px; margin-bottom: 2px;">Blank %</div><div style="font-weight: 600; font-size: 16px;">${blankValue}</div>`;
                    }
                } else {
                    pctBlankDisplay = '<div style="color: var(--gray-600); font-size: 12px; margin-bottom: 2px;">Blank %</div><div style="font-weight: 600; font-size: 16px;">N/A</div>';
                }

                let cssClasses = 'stat-card';
                if (ps.num_graded >= ps.num_total && ps.num_total > 0) {
                    cssClasses += ' fully-graded';
                }
                if (ps.mean_normalized !== null && ps.mean_normalized !== undefined) {
                    if (ps.mean_normalized >= 0.9) {
                        cssClasses += ' performance-excellent';
                    } else if (ps.mean_normalized >= 0.75) {
                        cssClasses += ' performance-good';
                    } else if (ps.mean_normalized >= 0.6) {
                        cssClasses += ' performance-moderate';
                    } else if (ps.mean_normalized >= 0.5) {
                        cssClasses += ' performance-poor';
                    } else {
                        cssClasses += ' performance-verypoor';
                    }
                }

                return `
                    <div class="${cssClasses}" data-problem-number="${ps.problem_number}" style="cursor: pointer; transition: all 0.2s;"
                         onmouseenter="this.style.transform='translateY(-4px)'; this.style.boxShadow='0 4px 12px rgba(0,0,0,0.15)';"
                         onmouseleave="this.style.transform=''; this.style.boxShadow='';"
                         onclick="reviewProblemFromStats(${ps.problem_number})">
                        <h3 style="margin-bottom: 12px; border-bottom: 2px solid var(--primary-color); padding-bottom: 8px;">Problem ${ps.problem_number}</h3>

                        <div style="display: grid; grid-template-columns: 2fr 1fr; gap: 8px; margin-bottom: 8px;">
                            <div style="text-align: left;">
                                <div style="color: var(--gray-600); font-size: 12px; margin-bottom: 2px;">Mean ± Std Dev</div>
                                <div style="font-weight: 600; font-size: 16px;">${meanPlusMinusText}</div>
                            </div>
                            <div style="text-align: right;">
                                <div style="color: var(--gray-600); font-size: 12px; margin-bottom: 2px;">Median</div>
                                <div style="font-weight: 600; font-size: 16px;">${medianText}</div>
                            </div>
                        </div>
                        <div style="display: grid; grid-template-columns: 2fr 1fr; gap: 8px; margin-bottom: 12px;">
                            <div style="text-align: left;">
                                <div style="color: var(--gray-600); font-size: 12px; margin-bottom: 2px;">Normalized</div>
                                <div style="font-weight: 600; font-size: 16px;">${meanNormPlusMinusText}</div>
                            </div>
                            <div style="text-align: right;">
                                ${pctBlankDisplay}
                            </div>
                        </div>

                        <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-bottom: 12px; padding-top: 8px; border-top: 1px solid var(--gray-200);">
                            <div style="text-align: center;">
                                <div style="color: var(--gray-600); font-size: 11px;">Min</div>
                                <div style="font-weight: 500;">${minText}</div>
                            </div>
                            <div style="text-align: center;">
                                <div style="color: var(--gray-600); font-size: 11px;">Max</div>
                                <div style="font-weight: 500;">${maxText}</div>
                            </div>
                            <div style="text-align: center;">
                                <div style="color: var(--gray-600); font-size: 11px;">Out of</div>
                                <div style="font-weight: 500;">${maxPointsText}</div>
                            </div>
                        </div>

                        <div style="padding-top: 8px; border-top: 1px solid var(--gray-200); text-align: center;">
                            <div style="color: var(--gray-700); font-size: 13px; font-weight: 500;">
                                Graded: ${ps.num_graded} / ${ps.num_total} (${problemProgress.toFixed(0)}%)
                            </div>
                        </div>
                        <div style="margin-top: 6px; font-size: 13px; text-align: center;">
                            AI Blank: ${renderAiBlankEstimate(ps)}
                        </div>
                    </div>
                `;
            }).join('');
            container.innerHTML += '<div class="problem-stats-grid">' + problemStatsHtml + '</div>';
        }

        // Add student scores table (collapsible, hidden by default)
        if (scoresData.students.length > 0) {
            container.innerHTML += `
                <h3 style="margin-top: 30px; cursor: pointer; user-select: none;"
                    id="student-scores-header"
                    onclick="toggleStudentScores()"
                    title="Click to expand/collapse">
                    <span id="student-scores-toggle">▶</span> Student Scores (${scoresData.students.length})
                </h3>
            `;
            const isTA = currentUser && currentUser.role === 'ta';
            const canDeleteSubmissions = currentUser && currentUser.role === 'instructor';

            const studentScoresHtml = `
                <div id="student-scores-container" style="display: none;">
                    <table class="student-scores-table">
                        <thead>
                            <tr>
                                ${!isTA ? `
                                <th class="sortable" onclick="sortStudentTable('name')" data-sort="name">
                                    Student Name <span class="sort-indicator"></span>
                                </th>
                                ` : ''}
                                <th class="sortable" onclick="sortStudentTable('progress')" data-sort="progress">
                                    Progress <span class="sort-indicator"></span>
                                </th>
                                <th class="sortable" onclick="sortStudentTable('score')" data-sort="score"
                                    title="Points earned on problems graded so far">
                                    Score <span class="sort-indicator"></span>
                                </th>
                                <th class="sortable" onclick="sortStudentTable('gradedMax')" data-sort="gradedMax"
                                    title="Maximum points possible on the problems graded so far">
                                    Graded Max <span class="sort-indicator"></span>
                                </th>
                                <th class="sortable" onclick="sortStudentTable('percent')" data-sort="percent"
                                    title="Score as a percentage of the graded max">
                                    Effective % <span class="sort-indicator"></span>
                                </th>
                                <th class="student-actions-cell">Actions</th>
                            </tr>
                        </thead>
                        <tbody id="student-scores-tbody">
                            ${scoresData.students.map(s => {
                                const displayName = getStudentDisplayName(s);
                                const escapedName = escapeHtml(displayName);
                                const progressRatio = s.total_problems > 0 ? (s.graded_problems / s.total_problems) : 0;
                                const gradedMax = s.graded_max_points || 0;
                                const hasPercent = s.effective_percentage !== null && s.effective_percentage !== undefined;
                                return `
                                <tr class="${s.is_complete ? 'complete' : 'incomplete'}"
                                    data-name="${escapeHtml(displayName)}"
                                    data-progress="${progressRatio}"
                                    data-score="${s.total_score || 0}"
                                    data-graded-max="${gradedMax}"
                                    data-percent="${hasPercent ? s.effective_percentage : -1}">
                                    ${!isTA ? `<td>${escapedName}</td>` : ''}
                                    <td>${s.graded_problems} / ${s.total_problems}</td>
                                    <td>${s.total_score ? s.total_score.toFixed(2) : '0.00'}</td>
                                    <td>${gradedMax.toFixed(2)}</td>
                                    <td>${hasPercent ? `${s.effective_percentage.toFixed(1)}%` : '—'}</td>
                                    <td class="student-actions-cell">
                                        <div class="student-actions">
                                            <button
                                                type="button"
                                                class="btn btn-secondary btn-small student-action-btn"
                                                data-action="view-exam"
                                                data-submission-id="${s.submission_id}"
                                                data-student-name="${escapedName}"
                                                ${s.has_exam_pdf ? '' : 'disabled title="Exam PDF not available"'}>
                                                ${s.has_exam_pdf ? 'View Exam' : 'No PDF'}
                                            </button>
                                            ${canDeleteSubmissions ? `
                                            <button
                                                type="button"
                                                class="btn btn-danger btn-small student-action-btn"
                                                data-action="remove-submission"
                                                data-submission-id="${s.submission_id}"
                                                data-student-name="${escapedName}">
                                                Remove
                                            </button>
                                            ` : ''}
                                        </div>
                                    </td>
                                </tr>
                            `;
                            }).join('')}
                        </tbody>
                    </table>
                </div>
            `;
            container.innerHTML += studentScoresHtml;

            document.querySelectorAll('.student-action-btn[data-action="view-exam"]').forEach(button => {
                button.addEventListener('click', () => {
                    if (button.disabled) {
                        return;
                    }
                    const submissionId = button.dataset.submissionId;
                    const studentName = button.dataset.studentName || 'Submission';
                    openStudentExamModal(submissionId, studentName);
                });
            });

            document.querySelectorAll('.student-action-btn[data-action="remove-submission"]').forEach(button => {
                button.addEventListener('click', async () => {
                    const submissionId = button.dataset.submissionId;
                    const studentName = button.dataset.studentName || 'Submission';
                    await removeSubmissionFromStats(submissionId, studentName, button);
                });
            });
        }

        bindStatsControls();

        // Load TA assignments for instructors
        if (typeof loadSessionAssignments === 'function') {
            await loadSessionAssignments();
        }
        lastSessionStats = stats;
        statsLoadedSessionId = sessionId;
    } catch (error) {
        console.error('Failed to load statistics:', error);
    }
}

const finalizeUploadState = {
    stats: null,
    canvasInfo: null,
    students: [],
};

async function readCanvasApiResponse(response, fallbackMessage) {
    const rawBody = await response.text();
    let payload = null;
    if (rawBody) {
        try {
            payload = JSON.parse(rawBody);
        } catch (_) {
            // Reverse proxies and unhandled server failures may return HTML or
            // plain text. Do not surface a JSON parsing error to instructors.
        }
    }
    if (!response.ok) {
        throw new Error(payload?.detail || `${fallbackMessage} (HTTP ${response.status}).`);
    }
    if (payload === null) {
        throw new Error(`${fallbackMessage}: the server returned an invalid response.`);
    }
    return payload;
}

function getCanvasTargetControls(kind = 'config') {
    if (kind === 'finalize') {
        return {
            dialog: document.getElementById('finalize-upload-dialog'),
            envSelect: document.getElementById('finalize-canvas-env-select'),
            courseSelect: document.getElementById('finalize-canvas-course-select'),
            assignmentSelect: document.getElementById('finalize-canvas-assignment-select'),
            summary: document.getElementById('finalize-canvas-target-summary'),
        };
    }

    return {
        dialog: document.getElementById('canvas-target-dialog'),
        envSelect: document.getElementById('canvas-env-select'),
        courseSelect: document.getElementById('canvas-course-select'),
        assignmentSelect: document.getElementById('canvas-assignment-select'),
        summary: null,
    };
}

async function loadCanvasCoursesFor(controls) {
    const useProd = controls.envSelect.value === 'true';

    controls.courseSelect.innerHTML = '<option value="">Loading courses...</option>';
    controls.courseSelect.disabled = true;
    controls.assignmentSelect.innerHTML = '<option value="">Select a course first</option>';
    controls.assignmentSelect.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/canvas/courses?use_prod=${useProd}`);
        const data = await readCanvasApiResponse(response, 'Failed to load Canvas courses');

        controls.courseSelect.innerHTML = '<option value="">-- Select a Course --</option>';
        data.courses.forEach(course => {
            const option = document.createElement('option');
            option.value = course.id;
            option.textContent = `${course.is_favorite ? '⭐ ' : ''}${course.name}`;
            controls.courseSelect.appendChild(option);
        });
        controls.courseSelect.disabled = false;
    } catch (error) {
        console.error('Failed to load courses:', error);
        controls.courseSelect.innerHTML = '<option value="">Failed to load courses</option>';
    }
}

async function loadCanvasAssignmentsFor(controls, courseId) {
    if (!courseId) {
        controls.assignmentSelect.innerHTML = '<option value="">Select a course first</option>';
        controls.assignmentSelect.disabled = true;
        return;
    }

    const useProd = controls.envSelect.value === 'true';
    controls.assignmentSelect.innerHTML = '<option value="">Loading assignments...</option>';
    controls.assignmentSelect.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/canvas/courses/${courseId}/assignments?use_prod=${useProd}`);
        const data = await readCanvasApiResponse(response, 'Failed to load Canvas assignments');

        controls.assignmentSelect.innerHTML = '<option value="">-- Select an Assignment --</option>';
        data.assignments.forEach(assignment => {
            const option = document.createElement('option');
            option.value = assignment.id;
            option.textContent = assignment.name;
            controls.assignmentSelect.appendChild(option);
        });
        controls.assignmentSelect.disabled = false;
    } catch (error) {
        console.error('Failed to load assignments:', error);
        controls.assignmentSelect.innerHTML = '<option value="">Failed to load assignments</option>';
    }
}

function updateFinalizeCanvasTargetSummary() {
    const controls = getCanvasTargetControls('finalize');
    const courseText = controls.courseSelect.options[controls.courseSelect.selectedIndex]?.textContent || 'No course selected';
    const assignmentText = controls.assignmentSelect.options[controls.assignmentSelect.selectedIndex]?.textContent || 'No assignment selected';
    const savedTarget = finalizeUploadState.canvasInfo;
    const matchesSavedTarget = savedTarget
        && String(savedTarget.course_id) === controls.courseSelect.value
        && String(savedTarget.assignment_id) === controls.assignmentSelect.value;
    const url = matchesSavedTarget ? (savedTarget.canvas_url || '') : '';
    controls.summary.innerHTML = `
        <div><strong>Canvas instance:</strong> ${escapeHtml(savedTarget?.configured_canvas_url || '')}</div>
        <div><strong>Course:</strong> ${courseText}</div>
        <div><strong>Assignment:</strong> ${assignmentText}</div>
        <div><strong>Canvas URL:</strong> ${url ? `<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>` : 'Will update after target is saved'}</div>
    `;
}

function setFinalizeUploadStatus(message, tone = 'info') {
    const status = document.getElementById('finalize-upload-status');
    if (!message) {
        status.style.display = 'none';
        status.textContent = '';
        return;
    }

    const palette = {
        info: { background: '#eff6ff', color: '#1d4ed8' },
        warning: { background: '#fff7ed', color: '#c2410c' },
        error: { background: '#fef2f2', color: '#b91c1c' },
    };
    const colors = palette[tone] || palette.info;
    status.style.display = 'block';
    status.style.background = colors.background;
    status.style.color = colors.color;
    status.textContent = message;
}

async function populateCanvasTargetControls(kind, info) {
    const controls = getCanvasTargetControls(kind);
    if (kind === 'config') document.getElementById('canvas-target-instance').textContent = info.configured_canvas_url;
    controls.envSelect.value = 'true';
    await loadCanvasCoursesFor(controls);
    controls.courseSelect.value = String(info.course_id);
    await loadCanvasAssignmentsFor(controls, info.course_id);
    controls.assignmentSelect.value = String(info.assignment_id);
    if (kind === 'finalize') {
        updateFinalizeCanvasTargetSummary();
    }
}

async function refreshCurrentSession() {
    const response = await fetch(`${API_BASE}/sessions/${currentSession.id}`);
    currentSession = await readCanvasApiResponse(response, 'Failed to refresh the grading session');
    updateSessionInfo();
}

async function updateCanvasConfigFromControls(kind) {
    const controls = getCanvasTargetControls(kind);
    const courseId = controls.courseSelect.value;
    const assignmentId = controls.assignmentSelect.value;
    const useProd = controls.envSelect.value === 'true';

    if (!courseId || !assignmentId) {
        throw new Error('Please select both a course and an assignment');
    }

    const canvasInfoResponse = await fetch(`${API_BASE}/sessions/${currentSession.id}/canvas-info`);
    const info = await readCanvasApiResponse(canvasInfoResponse, 'Failed to load Canvas target');
    if (!info.target_confirmed && !confirm(`Confirm this session should use ${info.configured_canvas_url} for Canvas uploads? Check the selected course, assignment, and student matches before continuing.`)) {
        throw new Error('Canvas target confirmation cancelled.');
    }

    const response = await fetch(
        `${API_BASE}/sessions/${currentSession.id}/canvas-config?course_id=${courseId}&assignment_id=${assignmentId}&use_prod=${useProd}&confirmed_canvas_url=${encodeURIComponent(info.configured_canvas_url)}`,
        { method: 'PUT' }
    );

    const result = await readCanvasApiResponse(response, 'Failed to update Canvas configuration');

    await refreshCurrentSession();

    const updatedCanvasInfoResponse = await fetch(`${API_BASE}/sessions/${currentSession.id}/canvas-info`);
    finalizeUploadState.canvasInfo = await readCanvasApiResponse(
        updatedCanvasInfoResponse, 'Failed to load the updated Canvas target');
    if (kind === 'finalize') {
        updateFinalizeCanvasTargetSummary();
    }
    return result;
}

function isFinalizeUploadableStudent(student) {
    return Boolean(student.canvas_user_id) && student.is_complete;
}

function formatFinalizeStudentScore(student) {
    const score = Number(student.total_score || 0);
    const maxPoints = Number(student.total_max_points || 0);
    if (maxPoints > 0) {
        return `${score.toFixed(2)} / ${maxPoints.toFixed(2)}`;
    }
    return score.toFixed(2);
}

function getSelectedFinalizeSubmissionIds() {
    return finalizeUploadState.students
        .filter(student => isFinalizeUploadableStudent(student) && student.selected !== false)
        .map(student => student.submission_id);
}

function updateFinalizeUploadSummary() {
    const selectedIds = getSelectedFinalizeSubmissionIds();
    const uploadable = finalizeUploadState.students.filter(isFinalizeUploadableStudent);
    const blocked = finalizeUploadState.students.length - uploadable.length;
    const summary = document.getElementById('finalize-upload-summary');
    const confirmBtn = document.getElementById('finalize-upload-confirm-btn');

    let text = `Selected ${selectedIds.length} of ${uploadable.length} uploadable students.`;
    if (blocked > 0) {
        text += ` ${blocked} student${blocked === 1 ? '' : 's'} cannot be uploaded yet.`;
    }
    summary.textContent = text;
    confirmBtn.textContent = selectedIds.length === 1
        ? 'Upload 1 Student'
        : `Upload ${selectedIds.length} Students`;
    confirmBtn.disabled = selectedIds.length === 0;
}

function renderFinalizeUploadStudents() {
    const container = document.getElementById('finalize-upload-student-list');
    container.innerHTML = '';

    if (!finalizeUploadState.students.length) {
        container.innerHTML = '<div style="color: var(--gray-700); padding: 18px; border: 1px dashed var(--gray-300); border-radius: 8px;">No students are available for this session.</div>';
        updateFinalizeUploadSummary();
        return;
    }

    finalizeUploadState.students.forEach(student => {
        const uploadable = isFinalizeUploadableStudent(student);
        if (student.selected === undefined) {
            student.selected = uploadable;
        }

        const row = document.createElement('div');
        row.style.cssText = 'border: 1px solid var(--gray-200); border-radius: 10px; padding: 12px; background: #fff;';

        const disabledReason = !student.canvas_user_id
            ? 'Not matched to a Canvas student'
            : !student.is_complete
                ? 'Grading is incomplete'
                : '';

        row.innerHTML = `
            <div style="display: flex; gap: 12px; align-items: flex-start; justify-content: space-between; flex-wrap: wrap;">
                <label class="checkbox-list-row" style="flex: 1; min-width: 260px;">
                    <input class="finalize-student-checkbox" type="checkbox" ${student.selected ? 'checked' : ''} ${uploadable ? '' : 'disabled'}>
                    <span class="checkbox-list-content">
                        <strong>${student.display_name || student.student_name || student.approximate_name || `Submission ${student.submission_id}`}</strong>
                        <div style="font-size: 13px; color: var(--gray-700); margin-top: 4px;">
                            Score: ${formatFinalizeStudentScore(student)}<br>
                            ${student.original_filename ? `File: ${student.original_filename}<br>` : ''}
                            ${student.canvas_user_id ? `Canvas ID: ${student.canvas_user_id}` : disabledReason}
                        </div>
                    </span>
                </label>
                <div style="display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end;">
                    <button type="button" class="btn btn-secondary btn-small finalize-preview-exam" ${student.has_exam_pdf ? '' : 'disabled'}>Preview Exam</button>
                    <button type="button" class="btn btn-secondary btn-small finalize-preview-feedback">Preview Feedback</button>
                </div>
            </div>
            ${disabledReason ? `<div style="margin-top: 10px; font-size: 12px; color: #b45309;">${disabledReason}</div>` : ''}
        `;

        row.querySelector('.finalize-student-checkbox').addEventListener('change', (e) => {
            student.selected = e.target.checked;
            updateFinalizeUploadSummary();
        });
        row.querySelector('.finalize-preview-exam').addEventListener('click', () => {
            openStudentExamModal(student.submission_id, student.display_name || student.student_name || 'Student');
        });
        row.querySelector('.finalize-preview-feedback').addEventListener('click', () => {
            openStudentFeedbackModal(student.submission_id, student.display_name || student.student_name || 'Student');
        });

        container.appendChild(row);
    });

    updateFinalizeUploadSummary();
}

function closeFinalizeUploadDialog() {
    document.getElementById('finalize-upload-dialog').style.display = 'none';
    setFinalizeUploadStatus('');
}

async function openFinalizeUploadDialog() {
    const dialog = document.getElementById('finalize-upload-dialog');
    dialog.style.display = 'flex';
    setFinalizeUploadStatus('Loading Canvas target and student upload preview...');

    const [statsResponse, canvasInfoResponse, scoresResponse] = await Promise.all([
        fetch(`${API_BASE}/sessions/${currentSession.id}/stats`),
        fetch(`${API_BASE}/sessions/${currentSession.id}/canvas-info`),
        fetch(`${API_BASE}/sessions/${currentSession.id}/student-scores`),
    ]);

    const [stats, canvasInfo, scoresData] = await Promise.all([
        readCanvasApiResponse(statsResponse, 'Failed to load grading statistics'),
        readCanvasApiResponse(canvasInfoResponse, 'Failed to load Canvas target'),
        readCanvasApiResponse(scoresResponse, 'Failed to load student scores'),
    ]);

    if (stats.problems_graded < stats.total_problems) {
        throw new Error(`Cannot finalize: ${stats.total_problems - stats.problems_graded} problems still ungraded. Please complete all grading first.`);
    }

    finalizeUploadState.stats = stats;
    finalizeUploadState.canvasInfo = canvasInfo;
    finalizeUploadState.students = (scoresData.students || []).map(student => ({
        ...student,
        selected: isFinalizeUploadableStudent(student),
    }));

    document.getElementById('finalize-clobber-feedback').checked = false;
    document.getElementById('finalize-suppress-feedback').checked = false;
    await populateCanvasTargetControls('finalize', canvasInfo);
    renderFinalizeUploadStudents();

    const blocked = finalizeUploadState.students.filter(student => !isFinalizeUploadableStudent(student)).length;
    if (blocked > 0) {
        setFinalizeUploadStatus(`${blocked} student${blocked === 1 ? '' : 's'} cannot be uploaded because they are not fully ready for Canvas.`, 'warning');
    } else {
        setFinalizeUploadStatus('');
    }
}

async function startFinalization(options) {
    const progressDiv = document.getElementById('finalization-progress');
    const messageDiv = document.getElementById('finalization-message');
    const progressBar = document.getElementById('finalization-progress-bar');

    progressDiv.style.display = 'block';
    messageDiv.textContent = 'Initializing finalization...';
    progressBar.style.width = '0%';
    document.getElementById('finalize-btn').disabled = true;

    const response = await fetch(`${API_BASE}/finalize/${currentSession.id}/finalize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(options),
    });

    if (!response.ok) {
        progressDiv.style.display = 'none';
        document.getElementById('finalize-btn').disabled = false;
        await readCanvasApiResponse(response, 'Finalization failed');
    }

    messageDiv.textContent = 'Starting finalization...';
    closeFinalizeUploadDialog();
    connectToFinalizationStream();
}

// Change Canvas Target button
document.getElementById('change-canvas-target-btn').onclick = async () => {
    if (!currentSession) return;
    if (currentSession.mock_roster) {
        showNotification('Mock roster sessions cannot update Canvas targets.');
        return;
    }

    const dialog = document.getElementById('canvas-target-dialog');
    dialog.style.display = 'flex';

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/canvas-info`);
        const info = await response.json();
        if (!response.ok) {
            throw new Error(info.detail || 'Failed to load current Canvas configuration');
        }
        await populateCanvasTargetControls('config', info);
    } catch (error) {
        console.error('Failed to load current Canvas config:', error);
        alert(`Failed to load current Canvas config: ${error.message}`);
    }
};

document.getElementById('canvas-env-select').onchange = () => {
    loadCanvasCoursesFor(getCanvasTargetControls('config'));
};
document.getElementById('canvas-course-select').onchange = (e) => {
    loadCanvasAssignmentsFor(getCanvasTargetControls('config'), e.target.value);
};

document.getElementById('finalize-canvas-env-select').onchange = async () => {
    const controls = getCanvasTargetControls('finalize');
    await loadCanvasCoursesFor(controls);
    updateFinalizeCanvasTargetSummary();
};
document.getElementById('finalize-canvas-course-select').onchange = async (e) => {
    const controls = getCanvasTargetControls('finalize');
    await loadCanvasAssignmentsFor(controls, e.target.value);
    updateFinalizeCanvasTargetSummary();
};
document.getElementById('finalize-canvas-assignment-select').onchange = updateFinalizeCanvasTargetSummary;

document.getElementById('cancel-canvas-target-btn').onclick = () => {
    document.getElementById('canvas-target-dialog').style.display = 'none';
};

document.getElementById('save-canvas-target-btn').onclick = async () => {
    try {
        const result = await updateCanvasConfigFromControls('config');
        alert(`Canvas target updated!\n\nCourse: ${result.course_name}\nAssignment: ${result.assignment_name}`);
        document.getElementById('canvas-target-dialog').style.display = 'none';
    } catch (error) {
        console.error('Failed to update Canvas config:', error);
        alert(error.message || 'Failed to update Canvas configuration. Please try again.');
    }
};

// Export session button
document.getElementById('export-session-btn').onclick = async () => {
    if (!currentSession) return;

    try {
        // Fetch export data
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/export`);

        if (!response.ok) {
            throw new Error('Export failed');
        }

        // Get filename from Content-Disposition header or generate default
        const contentDisposition = response.headers.get('Content-Disposition');
        let filename = `grading_session_${currentSession.id}.json`;
        if (contentDisposition) {
            const filenameMatch = contentDisposition.match(/filename="?([^"]+)"?/);
            if (filenameMatch) {
                filename = filenameMatch[1];
            }
        }

        // Download the file
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);

        alert('Session exported successfully! Save this file to resume grading later.');

    } catch (error) {
        console.error('Export failed:', error);
        alert('Failed to export session. Please try again.');
    }
};

// Export the student-facing feedback layout with full-credit scores, default
// feedback, and explanations, without any student's grading data.
document.getElementById('export-blank-feedback-btn').onclick = async () => {
    if (!currentSession) return;

    try {
        const response = await fetch(
            `${API_BASE}/finalize/${currentSession.id}/blank-feedback-example`
        );
        if (!response.ok) {
            const error = await response.json().catch(() => ({}));
            throw new Error(error.detail || 'Export failed');
        }

        const contentDisposition = response.headers.get('Content-Disposition');
        const filenameMatch = contentDisposition?.match(/filename="?([^\"]+)"?/);
        const filename = filenameMatch?.[1] ||
            `feedback-example-session-${currentSession.id}.html`;
        const url = window.URL.createObjectURL(await response.blob());
        const link = document.createElement('a');
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.URL.revokeObjectURL(url);
    } catch (error) {
        console.error('Feedback example export failed:', error);
        alert(`Failed to export feedback example: ${error.message}`);
    }
};

document.getElementById('close-finalize-upload-btn').onclick = closeFinalizeUploadDialog;
document.getElementById('finalize-upload-cancel-btn').onclick = closeFinalizeUploadDialog;
document.getElementById('finalize-select-all-btn').onclick = () => {
    finalizeUploadState.students.forEach(student => {
        if (isFinalizeUploadableStudent(student)) {
            student.selected = true;
        }
    });
    renderFinalizeUploadStudents();
};
document.getElementById('finalize-select-none-btn').onclick = () => {
    finalizeUploadState.students.forEach(student => {
        if (isFinalizeUploadableStudent(student)) {
            student.selected = false;
        }
    });
    renderFinalizeUploadStudents();
};

document.getElementById('finalize-upload-confirm-btn').onclick = async () => {
    const confirmBtn = document.getElementById('finalize-upload-confirm-btn');
    const selectedSubmissionIds = getSelectedFinalizeSubmissionIds();
    if (!selectedSubmissionIds.length) {
        setFinalizeUploadStatus('Select at least one student to upload.', 'error');
        return;
    }

    confirmBtn.disabled = true;
    confirmBtn.textContent = 'Preparing Upload...';
    setFinalizeUploadStatus('Saving Canvas target and starting upload...');

    try {
        await updateCanvasConfigFromControls('finalize');
        await startFinalization({
            clobber_feedback: document.getElementById('finalize-clobber-feedback').checked,
            keep_previous_best: true,
            suppress_feedback: document.getElementById('finalize-suppress-feedback').checked,
            submission_ids: selectedSubmissionIds,
        });
    } catch (error) {
        console.error('Failed to start finalization:', error);
        setFinalizeUploadStatus(error.message || 'Failed to start finalization.', 'error');
        confirmBtn.disabled = false;
        updateFinalizeUploadSummary();
    }
};

// Finalize and upload to Canvas
document.getElementById('finalize-btn').onclick = async () => {
    if (!currentSession) return;
    if (currentSession.mock_roster) {
        showNotification('Mock roster sessions cannot be finalized to Canvas.');
        return;
    }

    try {
        await openFinalizeUploadDialog();
    } catch (error) {
        console.error('Failed to open finalize upload dialog:', error);
        closeFinalizeUploadDialog();
        alert('Failed to prepare finalization: ' + error.message);
    }
};

// Listen for finalization status via SSE
let finalizationEventSource = null;

function connectToFinalizationStream() {
    // Close existing connection if any
    if (finalizationEventSource) {
        finalizationEventSource.close();
    }

    const streamUrl = `${API_BASE}/finalize/${currentSession.id}/finalize-stream`;
    console.log('Connecting to finalization SSE stream:', streamUrl);

    finalizationEventSource = new EventSource(streamUrl);

    finalizationEventSource.addEventListener('connected', (e) => {
        console.log('SSE connected for finalization progress');
    });

    finalizationEventSource.addEventListener('start', (e) => {
        const data = JSON.parse(e.data);
        console.log('Finalization started:', data);
        document.getElementById('finalization-message').textContent = data.message;
    });

    finalizationEventSource.addEventListener('progress', (e) => {
        const data = JSON.parse(e.data);
        console.log('Finalization progress:', data);

        document.getElementById('finalization-message').textContent = data.message;
        document.getElementById('finalization-progress-bar').style.width = `${data.progress}%`;
    });

    finalizationEventSource.addEventListener('complete', (e) => {
        const data = JSON.parse(e.data);
        console.log('Finalization complete:', data);

        finalizationEventSource.close();
        finalizationEventSource = null;

        document.getElementById('finalization-progress-bar').style.width = '100%';
        showNotification('Finalization complete! All grades have been uploaded to Canvas. 🎉', () => {
            location.reload();
        });
    });

    finalizationEventSource.addEventListener('error', (e) => {
        console.error('Finalization SSE error:', e);

        if (finalizationEventSource && finalizationEventSource.readyState === EventSource.CLOSED) {
            console.log('SSE connection closed');
            finalizationEventSource = null;
        } else {
            document.getElementById('finalization-progress').style.backgroundColor = '#fee2e2';
            document.getElementById('finalization-message').textContent = 'Connection error during finalization';
        }
    });
}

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
const retryPremiumBtn = document.getElementById('retry-premium-btn');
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

// Function to fetch transcription (with caching)
async function fetchTranscription(problemId, model = 'default') {
    // Keep the configured default separate from explicit tier retries.
    const cacheKey = model === 'default' ? 'default' : model;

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
const studentExamModal = document.getElementById('student-exam-modal');
const closeStudentExamModalBtn = document.getElementById('close-student-exam-modal');
const studentExamModalTitle = document.getElementById('student-exam-modal-title');
const studentExamLoading = document.getElementById('student-exam-loading');
const studentExamFrame = document.getElementById('student-exam-frame');
const studentFeedbackModal = document.getElementById('student-feedback-modal');
const closeStudentFeedbackModalBtn = document.getElementById('close-student-feedback-modal');
const studentFeedbackModalTitle = document.getElementById('student-feedback-modal-title');
const studentFeedbackLoading = document.getElementById('student-feedback-loading');
const studentFeedbackFrame = document.getElementById('student-feedback-frame');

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

closeStudentExamModalBtn.addEventListener('click', () => {
    closeStudentExamModal();
});

studentExamModal.addEventListener('click', (e) => {
    if (e.target === studentExamModal) {
        closeStudentExamModal();
    }
});

closeStudentFeedbackModalBtn.addEventListener('click', () => {
    closeStudentFeedbackModal();
});

studentFeedbackModal.addEventListener('click', (e) => {
    if (e.target === studentFeedbackModal) {
        closeStudentFeedbackModal();
    }
});

document.getElementById('finalize-upload-dialog').addEventListener('click', (e) => {
    if (e.target.id === 'finalize-upload-dialog') {
        closeFinalizeUploadDialog();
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
// AUTOGRADING FUNCTIONALITY
// =============================================================================

let autogradingEventSource = null;
let autogradeAllProblems = false;
let autogradingAllRunActive = false;

const startAutogradeBtn = document.getElementById('start-autograde-btn');
const startAutogradeAllBtn = document.getElementById('run-autograde-all-btn');
const autogradingModeModal = document.getElementById('autograding-mode-modal');
const autogradingModeCancelBtn = document.getElementById('autograding-mode-cancel-btn');
const autogradingModeContinueBtn = document.getElementById('autograding-mode-continue-btn');
const autogradingImageModal = document.getElementById('autograding-image-modal');
const autogradingImageCancelBtn = document.getElementById('autograding-image-cancel-btn');
const autogradingImageDryRunBtn = document.getElementById('autograding-image-dry-run-btn');
const autogradingImageStartBtn = document.getElementById('autograding-image-start-btn');
const autogradingImageBatchSize = document.getElementById('autograding-image-batch-size');
const autogradingImageQuality = document.getElementById('autograding-image-quality');
const autogradingImageIncludeAnswer = document.getElementById('autograding-image-include-answer');
const autogradingImageIncludeFeedback = document.getElementById('autograding-image-include-feedback');
const autogradingImageAutoAccept = document.getElementById('autograding-image-auto-accept');

async function startAutogradingTextRubricFlow() {
    if (!currentSession || !currentProblemNumber) return;

    // Show modal with extract phase
    const modal = document.getElementById('autograding-modal');
    const extractPhase = document.getElementById('autograding-extract-phase');
    const verifyPhase = document.getElementById('autograding-verify-phase');
    const progressPhase = document.getElementById('autograding-progress-phase');

    modal.style.display = 'flex';
    extractPhase.style.display = 'block';
    verifyPhase.style.display = 'none';
    progressPhase.style.display = 'none';

    try {
        // Extract question text
        const response = await fetch(`${API_BASE}/ai-grader/${currentSession.id}/extract-question`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ problem_number: currentProblemNumber })
        });

        if (!response.ok) {
            throw new Error('Failed to extract question text');
        }

        const data = await response.json();

        // Show verify phase
        extractPhase.style.display = 'none';
        verifyPhase.style.display = 'block';

        const questionTextArea = document.getElementById('autograding-question-text');
        questionTextArea.value = data.question_text;

        // Try to load existing rubric if available
        try {
            const rubricResponse = await fetch(`${API_BASE}/ai-grader/${currentSession.id}/rubric/${currentProblemNumber}`);
            if (rubricResponse.ok) {
                const rubricData = await rubricResponse.json();
                if (rubricData.rubric) {
                    // Render as table (rubric-table.js provides this function)
                    renderRubricTable(rubricData.rubric);
                }
            }
        } catch (error) {
            console.log('No existing rubric found, starting fresh');
        }

    } catch (error) {
        console.error('Failed to extract question:', error);
        modal.style.display = 'none';
        showNotification(`Failed to extract question: ${error.message}`);
    }
}

// Start Autograding button: choose mode first
startAutogradeBtn.addEventListener('click', () => {
    if (!currentSession || !currentProblemNumber) return;
    autogradeAllProblems = false;
    autogradingModeModal.style.display = 'flex';
});

startAutogradeAllBtn.addEventListener('click', () => {
    if (!currentSession) return;
    autogradeAllProblems = true;
    autogradingModeModal.style.display = 'flex';
});

autogradingModeCancelBtn.addEventListener('click', () => {
    autogradingModeModal.style.display = 'none';
    autogradeAllProblems = false;
});

autogradingModeContinueBtn.addEventListener('click', () => {
    const selected = document.querySelector('input[name="autograding-mode"]:checked');
    const mode = selected ? selected.value : 'text-rubric';

    autogradingModeModal.style.display = 'none';

    if (autogradeAllProblems && mode !== 'image-only') {
        showNotification('Running AI on all problems currently supports image-only mode.');
        autogradeAllProblems = false;
        return;
    }

    if (mode === 'text-rubric') {
        startAutogradingTextRubricFlow();
    } else {
        if (autogradeAllProblems) {
            autogradingImageAutoAccept.checked = true;
        }
        autogradingImageModal.style.display = 'flex';
    }
});

autogradingImageCancelBtn.addEventListener('click', () => {
    autogradingImageModal.style.display = 'none';
    autogradeAllProblems = false;
});

async function startImageOnlyAutograding(dryRun, allProblems = false) {
    if (!currentSession) return;
    if (!allProblems && !currentProblemNumber) return;

    const settings = {
        batch_size: autogradingImageBatchSize.value,
        image_quality: autogradingImageQuality.value,
        include_answer: autogradingImageIncludeAnswer.checked,
        include_default_feedback: autogradingImageIncludeFeedback.checked,
        auto_accept: autogradingImageAutoAccept.checked,
        dry_run: dryRun
    };

    autogradingImageModal.style.display = 'none';
    autogradingAllRunActive = allProblems;
    autogradeAllProblems = false;

    try {
        const modal = document.getElementById('autograding-modal');
        const extractPhase = document.getElementById('autograding-extract-phase');
        const verifyPhase = document.getElementById('autograding-verify-phase');
        const progressPhase = document.getElementById('autograding-progress-phase');

        modal.style.display = 'flex';
        extractPhase.style.display = 'none';
        verifyPhase.style.display = 'none';
        progressPhase.style.display = 'block';

        document.getElementById('autograding-progress-message').textContent =
            dryRun
                ? 'Starting image-only autograding dry run...'
                : (allProblems ? 'Starting image-only autograding for all problems...' : 'Starting image-only autograding...');
        document.getElementById('autograding-progress-bar').style.width = '0%';
        document.getElementById('autograding-current').textContent = '0';
        document.getElementById('autograding-total').textContent = '0';

        connectToAutogradingStream();

        const endpoint = allProblems
            ? `${API_BASE}/ai-grader/${currentSession.id}/autograde-all`
            : `${API_BASE}/ai-grader/${currentSession.id}/autograde`;
        const payload = allProblems
            ? { mode: 'image-only', settings }
            : { mode: 'image-only', problem_number: currentProblemNumber, settings };
        const response = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to start image-only autograding');
        }

        const data = await response.json();
        if (data.status === 'not_implemented') {
            modal.style.display = 'none';
            showNotification(data.message);
        }
    } catch (error) {
        console.error('Failed to start image-only autograding:', error);
        document.getElementById('autograding-modal').style.display = 'none';
        showNotification(`Failed to start image-only autograding: ${error.message}`);
        autogradingAllRunActive = false;
    }
}

autogradingImageStartBtn.addEventListener('click', () => {
    startImageOnlyAutograding(false, autogradeAllProblems);
});

autogradingImageDryRunBtn.addEventListener('click', () => {
    startImageOnlyAutograding(true, autogradeAllProblems);
});

// Cancel autograding
document.getElementById('autograding-cancel-btn').onclick = () => {
    const modal = document.getElementById('autograding-modal');
    modal.style.display = 'none';
};

// Generate rubric button
document.getElementById('generate-rubric-btn').onclick = async () => {
    const questionText = document.getElementById('autograding-question-text').value;

    if (!questionText.trim()) {
        alert('Please enter the question text first');
        return;
    }

    // Get max points from the UI
    const maxPointsInput = document.getElementById('max-points-input');
    const maxPoints = parseFloat(maxPointsInput.value) || 8;

    // Show loading state
    const rubricTextarea = document.getElementById('autograding-rubric-text');
    const rubricLoading = document.getElementById('rubric-loading');
    const generateBtn = document.getElementById('generate-rubric-btn');

    rubricLoading.style.display = 'block';
    rubricTextarea.style.display = 'none';
    generateBtn.disabled = true;

    try {
        // Generate rubric
        const response = await fetch(`${API_BASE}/ai-grader/${currentSession.id}/generate-rubric`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                problem_number: currentProblemNumber,
                question_text: questionText,
                max_points: maxPoints,
                num_examples: 3
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to generate rubric');
        }

        const data = await response.json();
        rubricTextarea.value = data.rubric;

    } catch (error) {
        console.error('Failed to generate rubric:', error);
        alert(`Failed to generate rubric: ${error.message}\n\nMake sure you have manually graded at least 3 submissions for this problem first.`);
    } finally {
        rubricLoading.style.display = 'none';
        rubricTextarea.style.display = 'block';
        generateBtn.disabled = false;
    }
};

// Confirm and start autograding
document.getElementById('autograding-confirm-btn').onclick = async () => {
    const questionText = document.getElementById('autograding-question-text').value;
    const rubricText = document.getElementById('autograding-rubric-text').value;

    if (!questionText.trim()) {
        alert('Please enter the question text');
        return;
    }

    // Get max points from the UI
    const maxPointsInput = document.getElementById('max-points-input');
    const maxPoints = parseFloat(maxPointsInput.value) || 8; // Default to 8 if not set

    // Hide verify phase, show progress phase
    const verifyPhase = document.getElementById('autograding-verify-phase');
    const progressPhase = document.getElementById('autograding-progress-phase');
    verifyPhase.style.display = 'none';
    progressPhase.style.display = 'block';

    // Connect to SSE stream before starting
    connectToAutogradingStream();

    try {
        // Save rubric if provided
        if (rubricText.trim()) {
            await fetch(`${API_BASE}/ai-grader/${currentSession.id}/save-rubric`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    problem_number: currentProblemNumber,
                    rubric: rubricText
                })
            });
        }

        // Start autograding
        const response = await fetch(`${API_BASE}/ai-grader/${currentSession.id}/autograde`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                mode: 'text-rubric',
                problem_number: currentProblemNumber,
                question_text: questionText,
                max_points: maxPoints
            })
        });

        if (!response.ok) {
            throw new Error('Failed to start autograding');
        }

        const data = await response.json();
        console.log('Autograding started:', data);

    } catch (error) {
        console.error('Failed to start autograding:', error);
        const modal = document.getElementById('autograding-modal');
        modal.style.display = 'none';
        showNotification(`Failed to start autograding: ${error.message}`);
    }
};

function connectToAutogradingStream() {
    const progressMessage = document.getElementById('autograding-progress-message');
    const progressBar = document.getElementById('autograding-progress-bar');
    const currentEl = document.getElementById('autograding-current');
    const totalEl = document.getElementById('autograding-total');

    // Close existing connection if any
    if (autogradingEventSource) {
        autogradingEventSource.close();
    }

    // Connect to SSE stream
    const streamUrl = `${API_BASE}/ai-grader/${currentSession.id}/autograde-stream`;
    autogradingEventSource = new EventSource(streamUrl);

    autogradingEventSource.addEventListener('connected', (e) => {
        console.log('SSE connected for autograding progress');
    });

    autogradingEventSource.addEventListener('start', (e) => {
        const data = JSON.parse(e.data);
        console.log('Autograding started:', data);
        progressMessage.textContent = data.message;
    });

    autogradingEventSource.addEventListener('progress', (e) => {
        const data = JSON.parse(e.data);
        console.log('Autograding progress:', data);

        progressMessage.textContent = data.message;
        progressBar.style.width = `${data.progress}%`;
        progressBar.textContent = `${data.progress}%`;
        currentEl.textContent = data.current;
        totalEl.textContent = data.total;
    });

    autogradingEventSource.addEventListener('complete', async (e) => {
        const data = JSON.parse(e.data);
        console.log('Autograding complete:', data);

        autogradingEventSource.close();
        autogradingEventSource = null;

        // Complete the progress bar
        progressBar.style.width = '100%';
        progressBar.textContent = '100%';
        progressMessage.textContent = data.message;

        // Close modal after a brief delay
        setTimeout(() => {
            const modal = document.getElementById('autograding-modal');
            modal.style.display = 'none';

            // Show completion message
            if (autogradingAllRunActive) {
                const message = `Autograding complete! ${data.graded} of ${data.total} problems graded.`;
                showNotification(message, async () => {
                    await loadStatistics();
                });
                autogradingAllRunActive = false;
            } else {
                showNotification(`Autograding complete! ${data.graded} of ${data.total} problems graded. Please review the AI suggestions.`, async () => {
                    // Reload current problem to show AI suggestion
                    await loadProblemOrMostRecent();
                });
            }
        }, 2000);
    });

    autogradingEventSource.addEventListener('error', (e) => {
        console.error('SSE error:', e);
        if (autogradingEventSource && autogradingEventSource.readyState === EventSource.CLOSED) {
            console.log('SSE connection closed');
            autogradingEventSource = null;
        } else {
            progressMessage.textContent = 'Connection error - autograding may still be running';
        }
        autogradingAllRunActive = false;
    });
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

// =============================================================================
// STUDENT TABLE SORTING
// =============================================================================

let currentSortColumn = null;
let currentSortDirection = 'asc';

function sortStudentTable(column) {
    const tbody = document.getElementById('student-scores-tbody');
    if (!tbody) return;

    const rows = Array.from(tbody.querySelectorAll('tr'));

    // Toggle direction if clicking same column, otherwise default to ascending
    if (currentSortColumn === column) {
        currentSortDirection = currentSortDirection === 'asc' ? 'desc' : 'asc';
    } else {
        currentSortColumn = column;
        currentSortDirection = 'asc';
    }

    // Sort rows based on column and direction
    rows.sort((a, b) => {
        let aVal, bVal;

        if (column === 'name') {
            aVal = a.dataset.name.toLowerCase();
            bVal = b.dataset.name.toLowerCase();
            return currentSortDirection === 'asc'
                ? aVal.localeCompare(bVal)
                : bVal.localeCompare(aVal);
        } else if (column === 'progress') {
            aVal = parseFloat(a.dataset.progress);
            bVal = parseFloat(b.dataset.progress);
        } else if (column === 'score') {
            aVal = parseFloat(a.dataset.score);
            bVal = parseFloat(b.dataset.score);
        } else if (column === 'gradedMax') {
            aVal = parseFloat(a.dataset.gradedMax);
            bVal = parseFloat(b.dataset.gradedMax);
        } else if (column === 'percent') {
            aVal = parseFloat(a.dataset.percent);
            bVal = parseFloat(b.dataset.percent);
        }

        // Numerical comparison
        if (currentSortDirection === 'asc') {
            return aVal - bVal;
        } else {
            return bVal - aVal;
        }
    });

    // Re-append rows in sorted order
    rows.forEach(row => tbody.appendChild(row));

    // Update sort indicators
    updateSortIndicators(column);
}

function updateSortIndicators(column) {
    // Clear all indicators
    document.querySelectorAll('.student-scores-table th .sort-indicator').forEach(indicator => {
        indicator.textContent = '';
    });

    // Set current indicator
    const th = document.querySelector(`.student-scores-table th[data-sort="${column}"]`);
    if (th) {
        const indicator = th.querySelector('.sort-indicator');
        if (indicator) {
            indicator.textContent = currentSortDirection === 'asc' ? ' ▲' : ' ▼';
        }
    }
}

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
