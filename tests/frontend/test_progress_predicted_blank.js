const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../../src/grading_web_ui/web_frontend/js/grading.js'), 'utf8');
const fn = source.slice(source.indexOf('function renderOverallProgressFromStats('),
    source.indexOf('function refreshOverallProgressFromCachedStats('));

function makeEl(id) {
    return { id, style: {}, children: [], className: '', textContent: '', innerHTML: '',
        appendChild(child) { this.children.push(child); } };
}
const ids = ['overall-progress-label', 'overall-problem-segments', 'current-problem-window',
    'current-problem-window-graded', 'current-problem-window-triaged',
    'current-problem-window-ungraded', 'current-problem-window-blank'];
const els = Object.fromEntries(ids.map((id) => [id, makeEl(id)]));
const context = vm.createContext({
    document: { getElementById: (id) => els[id], createElement: () => makeEl('') },
    updateProblemSelectUngradedCounts: () => {},
    subjectiveSettingsByProblem: new Map(),
    isGroupingMode: () => false,
    toNonNegativeNumber: (v, d) => (Number.isFinite(Number(v)) && Number(v) >= 0 ? Number(v) : d),
    currentProblemNumber: 2,
});
vm.runInContext(fn, context);

const stats = {
    total_problems: 30, problems_graded: 12, progress_percentage: 40,
    problem_stats: [
        { problem_number: 1, num_total: 10, num_graded: 10, num_predicted_blank_remaining: 0 },
        { problem_number: 2, num_total: 10, num_graded: 2, num_predicted_blank_remaining: 4 },
        { problem_number: 3, num_total: 10, num_graded: 0, num_predicted_blank_remaining: 5 },
    ],
};
context.renderOverallProgressFromStats(stats);

// Current problem: 4 of 10 predicted blank, inside the window.
assert.equal(els['current-problem-window-blank'].style.width, '40%');
assert.equal(els['current-problem-window-ungraded'].style.width, '80%');

const segments = els['overall-problem-segments'].children;
const blankStrips = (seg) => seg.children.filter((c) => c.className === 'problem-progress-segment-blank');
// Upcoming problem 3 gets a strip; finished and current problems do not.
assert.equal(blankStrips(segments[0]).length, 0);
assert.equal(blankStrips(segments[1]).length, 0);
assert.equal(blankStrips(segments[2]).length, 1);
assert.equal(blankStrips(segments[2])[0].style.width, '50%');

console.log('Progress predicted-blank tests passed');
