const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../../src/grading_web_ui/web_frontend/js/grading_core.js'), 'utf8');
const slice = (start, end) => source.slice(source.indexOf(start), source.indexOf(end));
const progressEl = { textContent: '' };
const context = vm.createContext({
    document: { getElementById: (id) => (id === 'grading-progress' ? progressEl : null) },
    isGroupingMode: (mode) => mode === 'grouping',
    toNonNegativeNumber: (v, d) => (Number.isFinite(Number(v)) && Number(v) >= 0 ? Number(v) : d),
});
vm.runInContext(slice('function formatLikelyLeftToGrade(', 'function getEstimatedRemainingBlankCount('), context);
vm.runInContext('var currentProblem = null;', context);

function show(problem) {
    vm.runInContext(`currentProblem = ${JSON.stringify(problem)};`, context);
    vm.runInContext('applyGradingTally(currentProblem); renderGradingProgressText();', context);
    return progressEl.textContent;
}
const grade = () => vm.runInContext('recordGradeInTally(currentProblem);', context);

// Fresh load from the server: 35 responses, 4 graded, 18 AI blank, 13 to grade.
const fresh = { id: 1, problem_number: 19, graded: false, current_index: 5, total_count: 35,
    ungraded_ai_blank: 18, ungraded_likely_nonblank: 13, transcription_is_blank: false };
vm.runInContext(`seedGradingTally(${JSON.stringify(fresh)});`, context);
assert.equal(show(fresh), '5 / 35 · ~13 left to grade (18 AI blank)');

// Grade it; the next problem comes from the prefetch queue with counts that
// are two grades stale. The display must count down, never jump back.
grade();
assert.equal(show({ id: 2, problem_number: 19, graded: false, current_index: 3, total_count: 35,
    ungraded_ai_blank: 18, ungraded_likely_nonblank: 15, transcription_is_blank: true }),
    '6 / 35 · ~12 left to grade (18 AI blank)');

// Grading an AI-blank response reduces the AI blank count, not "left to grade".
grade();
assert.equal(show({ id: 3, problem_number: 19, graded: false, current_index: 4, total_count: 35,
    ungraded_ai_blank: 18, ungraded_likely_nonblank: 14, transcription_is_blank: false }),
    '7 / 35 · ~12 left to grade (17 AI blank)');

// Skip: a different response is shown, nothing was graded, so no change.
assert.equal(show({ id: 4, problem_number: 19, graded: false, current_index: 5, total_count: 35,
    ungraded_ai_blank: 18, ungraded_likely_nonblank: 13, transcription_is_blank: false }),
    '7 / 35 · ~12 left to grade (17 AI blank)');

// Back to an already-graded response keeps its own counts and is not tallied.
const graded = { id: 1, problem_number: 19, graded: true, current_index: 5, total_count: 35,
    ungraded_ai_blank: 18, ungraded_likely_nonblank: 13 };
assert.equal(show(graded), '5 / 35 · ~13 left to grade (18 AI blank)');

// Over-grading (more submits than responses) never goes below zero or past the end.
for (let i = 0; i < 40; i += 1) grade();
const end = show({ id: 9, problem_number: 19, graded: false, current_index: 30, total_count: 35,
    ungraded_ai_blank: 2, ungraded_likely_nonblank: 1, transcription_is_blank: false });
assert.equal(end, '36 / 35 · ~0 left to grade (17 AI blank)');

// A different problem number is untouched by the old tally.
assert.equal(show({ id: 10, problem_number: 20, graded: false, current_index: 1, total_count: 35,
    ungraded_ai_blank: 9, ungraded_likely_nonblank: 26 }), '1 / 35 · ~26 left to grade (9 AI blank)');

// Resetting (problem switch / bulk change) stops applying the tally.
vm.runInContext('resetGradingTally();', context);
assert.equal(show({ id: 11, problem_number: 19, graded: false, current_index: 33, total_count: 35,
    ungraded_ai_blank: 1, ungraded_likely_nonblank: 1 }), '33 / 35 · ~1 left to grade (1 AI blank)');

console.log('Grading tally tests passed');
