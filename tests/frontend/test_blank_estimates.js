const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../../src/grading_web_ui/web_frontend/js/grading_stats.js'), 'utf8');
const context = vm.createContext({});
vm.runInContext(source.slice(source.indexOf('function renderAiBlankEstimate('), source.indexOf('async function loadStatistics(')), context);
const base = { num_total: 10, num_graded: 6, num_ai_analyzed: 10, pct_ai_blank: 20,
    num_ai_analyzed_remaining: 4, pct_ai_blank_remaining: 50 };
assert.match(context.renderAiBlankEstimate(base), /<strong>20\.0%<\/strong> \(50\.0%\)/);
assert.match(context.renderAiBlankEstimate({ ...base, num_graded: 10 }), /No responses left.*<strong>20\.0%<\/strong> \(N\/A\)/);
assert.match(context.renderAiBlankEstimate({ ...base, num_ai_analyzed: 0, pct_ai_blank: null,
    num_ai_analyzed_remaining: 0, pct_ai_blank_remaining: null }), /<strong>N\/A<\/strong> \(N\/A\)/);
assert.match(context.renderAiBlankEstimate({ ...base, pct_ai_blank: 0, pct_ai_blank_remaining: 0 }), /<strong>0\.0%<\/strong> \(0\.0%\)/);
assert.match(context.renderAiBlankEstimate({ ...base, num_ai_analyzed: 8, num_ai_analyzed_remaining: 3 }), /2 responses overall and 1 ungraded responses still without AI analysis/);
console.log('Blank estimate display tests passed');
