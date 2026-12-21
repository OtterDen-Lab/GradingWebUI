// Bulk review of responses the handwriting analysis judged blank. Every tile
// starts as "blank"; the grader flips the few that actually have work.

const confirmBlanksBtn = document.getElementById('confirm-blanks-btn');
const blankReviewDialog = document.getElementById('blank-review-dialog');
const blankReviewGrid = document.getElementById('blank-review-grid');
const blankReviewSummary = document.getElementById('blank-review-summary');
const blankReviewSize = document.getElementById('blank-review-size');
const blankReviewCancel = document.getElementById('blank-review-cancel');
const blankReviewApply = document.getElementById('blank-review-apply');
let blankReviewItems = [];
let blankReviewContext = null;

function updateBlankReviewSummary() {
    const notBlank = blankReviewItems.filter((item) => item.notBlank).length;
    const blank = blankReviewItems.length - notBlank;
    blankReviewSummary.textContent = blankReviewItems.length
        ? `${blankReviewItems.length} suspected blank: ${blank} will be graded blank (0 points), ${notBlank} sent back for grading.`
        : 'No ungraded responses are currently marked blank by handwriting analysis.';
    blankReviewApply.disabled = blankReviewItems.length === 0;
}

function toggleBlankReviewTile(item, tile) {
    item.notBlank = !item.notBlank;
    tile.classList.toggle('not-blank', item.notBlank);
    tile.setAttribute('aria-pressed', String(item.notBlank));
    tile.querySelector('.blank-review-label').textContent = item.notBlank ? 'Not blank' : 'Blank';
    updateBlankReviewSummary();
}

function renderBlankReviewGrid() {
    blankReviewGrid.innerHTML = '';
    const columns = document.createElement('div');
    columns.className = 'blank-review-columns';
    blankReviewGrid.append(columns);
    blankReviewItems.forEach((item, index) => {
        const tile = document.createElement('button');
        tile.type = 'button';
        tile.className = 'blank-review-tile';
        tile.setAttribute('aria-pressed', 'false');
        if (item.transcription) tile.title = item.transcription;
        const img = document.createElement('img');
        img.loading = 'lazy';
        img.alt = `Response ${item.id}`;
        img.src = `${API_BASE}/problems/${item.id}/image.png`;
        const label = document.createElement('span');
        label.className = 'blank-review-label';
        label.textContent = 'Blank';
        const number = document.createElement('span');
        number.className = 'blank-review-index';
        number.textContent = String(index + 1);
        tile.append(img, number, label);
        tile.addEventListener('click', () => toggleBlankReviewTile(item, tile));
        columns.append(tile);
    });
    updateBlankReviewSummary();
}

async function openBlankReviewDialog() {
    if (!currentSession?.id || !currentProblemNumber) {
        alert('Choose a problem first.');
        return;
    }
    blankReviewContext = {
        sessionId: currentSession.id,
        problemNumber: Number(currentProblemNumber),
    };
    blankReviewItems = [];
    blankReviewGrid.innerHTML = '';
    blankReviewSummary.textContent = 'Loading…';
    blankReviewApply.disabled = true;
    blankReviewDialog.style.display = 'flex';
    try {
        const { sessionId, problemNumber } = blankReviewContext;
        const response = await fetch(
            `${API_BASE}/problems/session/${sessionId}/${problemNumber}/suspected-blanks`);
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(payload.detail || 'Unable to load suspected blanks');
        blankReviewItems = payload.problems.map((problem) => ({ ...problem, notBlank: false }));
        renderBlankReviewGrid();
    } catch (error) {
        console.error('Failed to load suspected blanks:', error);
        blankReviewSummary.textContent = error.message;
    }
}

function closeBlankReviewDialog() {
    blankReviewDialog.style.display = 'none';
    blankReviewGrid.innerHTML = '';
    blankReviewItems = [];
}

async function applyBlankReview() {
    if (!blankReviewContext || blankReviewItems.length === 0) return;
    const { sessionId, problemNumber } = blankReviewContext;
    const body = {
        blank_problem_ids: blankReviewItems.filter((i) => !i.notBlank).map((i) => i.id),
        not_blank_problem_ids: blankReviewItems.filter((i) => i.notBlank).map((i) => i.id),
    };
    blankReviewApply.disabled = true;
    blankReviewApply.textContent = 'Applying…';
    try {
        const response = await fetch(
            `${API_BASE}/problems/session/${sessionId}/${problemNumber}/suspected-blanks/review`,
            {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
            });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(payload.detail || 'Unable to apply blank review');
        closeBlankReviewDialog();
        // Graded/flag state changed for many responses: drop cached "next"
        // payloads and move on from whatever is on screen if it was graded.
        invalidateNextProblemPrefetch();
        await updateOverallProgress();
        if (String(currentProblemNumber) === String(problemNumber)) {
            if (currentProblem && body.blank_problem_ids.includes(currentProblem.id)) {
                await loadNextProblem();
            } else {
                // Re-fetch so the on-screen response and tally reflect new counts.
                await refreshCurrentProblemAfterHandwritingBatch();
            }
        }
    } catch (error) {
        console.error('Failed to apply blank review:', error);
        alert(error.message);
    } finally {
        blankReviewApply.disabled = false;
        blankReviewApply.textContent = 'Apply';
    }
}

const blankReviewColumnsLabel = document.getElementById('blank-review-columns-label');
function applyBlankReviewColumns() {
    blankReviewGrid.style.setProperty('--blank-columns', blankReviewSize.value);
    blankReviewColumnsLabel.textContent = blankReviewSize.value;
    try {
        localStorage.setItem('blankReviewColumns', blankReviewSize.value);
    } catch (error) {
        // Storage can be unavailable (private mode); the slider still works.
    }
}
try {
    const savedColumns = localStorage.getItem('blankReviewColumns');
    if (savedColumns) blankReviewSize.value = savedColumns;
} catch (error) {
    // Ignore unavailable storage.
}
applyBlankReviewColumns();
blankReviewSize.addEventListener('input', applyBlankReviewColumns);
confirmBlanksBtn.addEventListener('click', openBlankReviewDialog);
blankReviewCancel.addEventListener('click', closeBlankReviewDialog);
blankReviewApply.addEventListener('click', applyBlankReview);
document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && blankReviewDialog.style.display === 'flex') {
        closeBlankReviewDialog();
    }
});
