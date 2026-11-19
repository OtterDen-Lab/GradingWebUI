const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../../src/grading_web_ui/web_frontend/js/matching.js'), 'utf8');
const select = { value: '102', dataset: {}, disabled: false };
const requests = [];
let fail = true;
const context = {
    currentSession: { id: 55 }, API_BASE: '/api',
    console: { error() {} },
    document: {
        addEventListener() {},
        getElementById: (id) => id === 'select-1' ? select : null,
        querySelectorAll: () => [select],
        querySelector: () => null,
    },
    fetch: async (url) => {
        requests.push(url);
        return { ok: !fail, json: async () => fail ? { detail: 'Service unavailable' } : { student_name: 'Two' } };
    },
};
vm.createContext(context);
vm.runInContext(source, context);
vm.runInContext(`allSubmissions = [{id: 1, document_id: 0, is_matched: true, canvas_user_id: 101}];
allStudents = [{user_id: 102, name: 'Two'}];`, context);
(async () => {
    await context.confirmSubmissionMatch(1);
    assert.equal(requests.length, 1);
    assert.match(requests[0], /\/match\?/);
    assert.equal(select.value, '102');
    assert.equal(select.disabled, false);
    assert.equal(vm.runInContext('allSubmissions[0].canvas_user_id', context), 101);
    assert.match(vm.runInContext('matchingActionStatus.message', context), /click Confirm to retry/);
    fail = false;
    await context.confirmSubmissionMatch(1);
    assert.equal(requests.length, 2);
    assert.equal(vm.runInContext('allSubmissions[0].canvas_user_id', context), 102);
    console.log('Matching confirmation tests passed');
})().catch((error) => { console.error(error); process.exitCode = 1; });
