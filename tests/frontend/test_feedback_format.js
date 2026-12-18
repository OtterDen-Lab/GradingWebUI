const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const elements = Object.fromEntries(['feedback-markdown', 'feedback-format-status', 'feedback-format-retry'].map(id => [id, {
    checked: false, disabled: true, hidden: true, textContent: '', addEventListener() {},
}]));
const requests = [];
const context = {
    currentSession: { id: 1 }, currentUser: { role: 'instructor' }, API_BASE: '/api',
    document: { getElementById: id => elements[id] },
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../../src/grading_web_ui/web_frontend/js/feedback_format.js'), 'utf8'), context);
const toggle = elements['feedback-markdown'];
const status = elements['feedback-format-status'];
const respond = (index, markdown, ok = true) => requests[index].resolve({ ok, status: ok ? 200 : 500, json: async () => ({ markdown }) });
(async () => {
    const first = context.loadFeedbackFormat();
    respond(0, true);
    await first;
    assert.equal(toggle.checked, true);
    assert.equal(toggle.disabled, false);
    toggle.checked = false;
    const save = context.saveFeedbackFormat();
    assert.equal(toggle.disabled, true);
    assert.match(requests[1].url, /sessions\/1\/feedback-format\?markdown=false/);
    assert.equal(requests[1].options.method, 'PUT');
    respond(1, false);
    await save;
    assert.match(status.textContent, /saved/);
    const reload = context.loadFeedbackFormat();
    respond(2, false);
    await reload;
    assert.equal(toggle.checked, false);

    // A failed save restores the last value confirmed by the server.
    toggle.checked = true;
    const failedSave = context.saveFeedbackFormat();
    respond(3, false, false);
    await failedSave;
    assert.equal(toggle.checked, false);
    assert.equal(toggle.disabled, false);
    assert.match(status.textContent, /Failed to save/);

    // A previous exam's late load cannot overwrite the current exam.
    const oldLoad = context.loadFeedbackFormat();
    context.currentSession = { id: 2 };
    const newLoad = context.loadFeedbackFormat();
    respond(5, true);
    await newLoad;
    respond(4, false);
    await oldLoad;
    assert.equal(toggle.checked, true);

    // The same protection applies to an in-flight save.
    toggle.checked = false;
    const oldSave = context.saveFeedbackFormat();
    context.currentSession = { id: 3 };
    const thirdLoad = context.loadFeedbackFormat();
    respond(7, true);
    await thirdLoad;
    respond(6, false);
    await oldSave;
    assert.equal(toggle.checked, true);
    assert.equal(toggle.disabled, false);

    const failedLoad = context.loadFeedbackFormat();
    respond(8, false, false);
    await failedLoad;
    assert.equal(toggle.disabled, true);
    assert.equal(elements['feedback-format-retry'].hidden, false);
    assert.match(status.textContent, /Failed to load/);
    const retry = context.loadFeedbackFormat();
    respond(9, false);
    await retry;
    assert.equal(toggle.disabled, false);
    assert.equal(elements['feedback-format-retry'].hidden, true);
    context.currentUser = { role: 'ta' };
    await context.loadFeedbackFormat();
    assert.equal(requests.length, 10);
    console.log('Feedback format tests passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
