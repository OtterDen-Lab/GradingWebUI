const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../../src/grading_web_ui/web_frontend/js/grading.js'), 'utf8');
const slice = (start, end) => source.slice(source.indexOf(start), source.indexOf(end));
const progressEl = { textContent: '' };
let fetchUrl = null;
let respond = null;
const context = vm.createContext({
    API_BASE: '/api',
    console,
    document: { getElementById: (id) => (id === 'grading-progress' ? progressEl : null) },
    isGroupingMode: () => false,
    fetch: (url) => { fetchUrl = url; return new Promise((resolve) => { respond = resolve; }); },
});
vm.runInContext(slice('function formatLikelyLeftToGrade(', 'function getEstimatedRemainingBlankCount('), context);
vm.runInContext('var currentSession = {id: 7}; var currentProblem = null;', context);

(async () => {
    // A prefetched problem with counts from two grades ago.
    vm.runInContext(`currentProblem = {problem_number: 3, graded: false, current_index: 4, total_count: 35,
        ungraded_ai_blank: 16, ungraded_likely_nonblank: 16};`, context);
    context.renderGradingProgressText();
    assert.equal(progressEl.textContent, '4 / 35 · ~16 left to grade (16 AI blank)');

    const pending = context.refreshCurrentProblemCounts();
    assert.equal(fetchUrl, '/api/problems/7/3/counts');
    respond({ ok: true, json: async () => ({ current_index: 6, total_count: 35,
        ungraded_ai_blank: 15, ungraded_likely_nonblank: 15 }) });
    await pending;
    assert.equal(progressEl.textContent, '6 / 35 · ~15 left to grade (15 AI blank)');

    // A late reply for a problem we already left must not overwrite the display.
    vm.runInContext(`currentProblem = {problem_number: 3, graded: false, current_index: 7, total_count: 35,
        ungraded_ai_blank: 14, ungraded_likely_nonblank: 14};`, context);
    const stale = context.refreshCurrentProblemCounts();
    vm.runInContext(`currentProblem = {problem_number: 3, graded: false, current_index: 8, total_count: 35,
        ungraded_ai_blank: 13, ungraded_likely_nonblank: 13};`, context);
    context.renderGradingProgressText();
    respond({ ok: true, json: async () => ({ current_index: 99, total_count: 35,
        ungraded_ai_blank: 0, ungraded_likely_nonblank: 0 }) });
    await stale;
    assert.equal(progressEl.textContent, '8 / 35 · ~13 left to grade (13 AI blank)');

    // Graded problems (reached via Back) keep their own position; no fetch.
    fetchUrl = null;
    vm.runInContext('currentProblem = {problem_number: 3, graded: true, current_index: 2, total_count: 35};', context);
    await context.refreshCurrentProblemCounts();
    assert.equal(fetchUrl, null);

    console.log('Live count refresh tests passed');
})().catch((error) => { console.error(error); process.exit(1); });
