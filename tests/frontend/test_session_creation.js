const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../../src/grading_web_ui/web_frontend/js/app.js'), 'utf8');
const button = { disabled: false };
const form = { dataset: {}, querySelector: () => button };
const controls = {
    'course-select': { value: '1', selectedIndex: 0, options: [{ textContent: 'Course' }] },
    'assignment-select': { value: '2', selectedIndex: 0, options: [{ textContent: 'Exam', dataset: { points: '100' } }] },
    'session-name-input': { value: 'Exam' },
    'canvas-points-input': { value: '' },
    'canvas-env-new': { value: 'true' },
};
const alerts = [];
let finishRequest;
let requests = 0;
const context = {
    API_BASE: '/api', currentSession: null,
    document: { getElementById: (id) => controls[id] },
    getSessionSource: () => 'canvas', getNameHandling: () => 'ai',
    getSessionQrScanSettings: () => ({ enabled: true, maxDpi: 300 }),
    alert: (message) => alerts.push(message), console: { error() {} },
    fetch: () => { requests++; return new Promise((resolve) => { finishRequest = resolve; }); },
    closeNewSessionModal() {}, updateSessionInfo() {}, navigateToSection() {},
};
vm.createContext(context);
vm.runInContext(source.slice(source.indexOf('async function readCreatedSession('), source.indexOf('\nfunction applySessionSourceMode')), context);
(async () => {
    for (const body of ['', '<html>Bad Gateway</html>']) {
        await assert.rejects(context.readCreatedSession(new Response(body, { status: 502 })), /HTTP 502.*Check the session list/);
    }
    await assert.rejects(context.readCreatedSession(new Response(JSON.stringify({ detail: 'Access denied' }), { status: 403 })), /HTTP 403.*Access denied/);
    await assert.rejects(context.readCreatedSession(new Response('', { status: 200 })), /HTTP 200.*may already have been created/);
    await assert.rejects(context.readCreatedSession(new Response('{}', { status: 200 })), /incomplete data/);
    await assert.rejects(context.readCreatedSession(new Response('null', { status: 500 })), /HTTP 500/);
    const event = { preventDefault() {}, currentTarget: form };
    const pending = context.createNewSession(event);
    assert.equal(button.disabled, true);
    await context.createNewSession(event);
    assert.equal(requests, 1);
    finishRequest(new Response('', { status: 503 }));
    await pending;
    assert.equal(button.disabled, false);
    assert.equal(form.dataset.submitting, undefined);
    assert.equal(context.currentSession, null);
    assert.match(alerts[0], /HTTP 503/);
    const retry = context.createNewSession(event);
    finishRequest(new Response(JSON.stringify({ id: 55 }), { status: 200 }));
    await retry;
    assert.equal(context.currentSession.id, 55);
    assert.equal(button.disabled, false);
    console.log('Session creation tests passed');
})().catch((error) => { console.error(error); process.exitCode = 1; });
