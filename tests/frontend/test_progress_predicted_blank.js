const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../../src/grading_web_ui/web_frontend/js/grading_core.js'), 'utf8');
const fn = source.slice(source.indexOf('function renderOverallProgressFromStats('),
    source.indexOf('function refreshOverallProgressFromCachedStats('));

function makeEl(id) {
    return { id, style: {}, children: [], className: '', textContent: '',
        // Like the DOM, assigning innerHTML replaces existing children.
        set innerHTML(value) { this.children = []; },
        get innerHTML() { return ''; },
        appendChild(child) { this.children.push(child); } };
}
const ids = ['overall-progress-label', 'overall-problem-segments', 'overall-problem-dividers', 'current-problem-window',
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
    total_problems: 30, problems_graded: 9, progress_percentage: 40,
    problem_stats: [
        { problem_number: 1, num_total: 10, num_graded: 7, num_predicted_blank_remaining: 2 },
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
// Earlier and later problems with ungraded work both get a strip; the current
// problem's strip is drawn by its window instead.
assert.equal(blankStrips(segments[0]).length, 1);
assert.equal(blankStrips(segments[0])[0].style.width, '20%');
assert.equal(blankStrips(segments[1]).length, 0);
assert.equal(blankStrips(segments[2]).length, 1);
assert.equal(blankStrips(segments[2])[0].style.width, '50%');

// A fully graded problem shows no strip even if stale counts linger.
context.renderOverallProgressFromStats({ ...stats, problem_stats: [
    { problem_number: 1, num_total: 10, num_graded: 10, num_predicted_blank_remaining: 3 },
    stats.problem_stats[1], stats.problem_stats[2]] });
assert.equal(blankStrips(els['overall-problem-segments'].children[0]).length, 0);

// One divider between each pair of problems, at the problem boundaries.
const dividers = els['overall-problem-dividers'].children;
assert.deepEqual(dividers.map((d) => d.style.left), ['33.33333333333333%', '66.66666666666666%']);

console.log('Progress predicted-blank tests passed');
