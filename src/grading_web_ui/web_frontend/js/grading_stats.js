// Statistics view: per-problem stats, section comparison and heatmaps,
// student score table, and student exam/feedback modals.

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
