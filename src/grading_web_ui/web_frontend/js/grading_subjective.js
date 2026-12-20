// Subjective and tag grading modes: buckets, triage, histogram, finalize
// and reopen.

function cloneDefaultSubjectiveBuckets() {
    return DEFAULT_SUBJECTIVE_BUCKETS.map((bucket) => ({ ...bucket }));
}

function sanitizeSubjectiveBucketId(label, fallbackIndex = 1) {
    const slug = (label || '')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '_')
        .replace(/^_+|_+$/g, '');
    return slug || `bucket_${fallbackIndex}`;
}

function bucketColorFromSeed(seedText) {
    const seed = String(seedText || 'bucket');
    let hash = 0;
    for (let i = 0; i < seed.length; i += 1) {
        hash = ((hash << 5) - hash) + seed.charCodeAt(i);
        hash |= 0;
    }
    const hue = Math.abs(hash) % 360;
    return `hsl(${hue}, 70%, 45%)`;
}

function getBucketColor(bucket, fallbackIndex = 1) {
    const explicitColor = (bucket?.color || '').trim();
    if (explicitColor) {
        return explicitColor;
    }
    const seed = bucket?.id || bucket?.label || `bucket_${fallbackIndex}`;
    return bucketColorFromSeed(seed);
}

function normalizeSubjectiveBuckets(rawBuckets = []) {
    return rawBuckets.map((bucket, index) => {
        const bucketLabel = (bucket?.label || '').trim() || `Bucket ${index + 1}`;
        const bucketId = (bucket?.id || '').trim() || sanitizeSubjectiveBucketId(bucketLabel, index + 1);
        return {
            id: bucketId,
            label: bucketLabel,
            color: getBucketColor({ id: bucketId, label: bucketLabel, color: bucket?.color }, index + 1)
        };
    });
}

function isGroupingMode(gradingMode) {
    return gradingMode === 'subjective' || gradingMode === 'tag';
}

function isTagMode(gradingMode) {
    return gradingMode === 'tag';
}

function normalizeGradingMode(gradingMode) {
    if (isGroupingMode(gradingMode)) return gradingMode;
    return 'calculation';
}

function normalizeTagIds(tagIds = []) {
    const normalized = [];
    const seen = new Set();
    tagIds.forEach((tagId) => {
        if (tagId === null || tagId === undefined) return;
        const value = String(tagId || '').trim();
        if (!value || seen.has(value)) return;
        seen.add(value);
        normalized.push(value);
    });
    normalized.sort();
    return normalized;
}

function parseTagSignature(signature) {
    if (!signature) return [];
    return normalizeTagIds(String(signature).split(TAG_SIGNATURE_DELIMITER));
}

function buildTagSignature(tagIds) {
    return normalizeTagIds(tagIds).join(TAG_SIGNATURE_DELIMITER);
}

function getBucketLabelMap(settings) {
    const labelMap = new Map();
    (settings?.buckets || []).forEach((bucket) => {
        if (!bucket?.id) return;
        labelMap.set(bucket.id, bucket.label || bucket.id);
    });
    return labelMap;
}

function formatTagSignatureLabel(signature, settings) {
    const tagIds = parseTagSignature(signature);
    if (tagIds.length === 0) return '(no tags)';
    const labelMap = getBucketLabelMap(settings);
    return tagIds.map((tagId) => labelMap.get(tagId) || tagId).join(' + ');
}

async function loadSubjectiveSettings(problemNumber, force = false) {
    if (!currentSession || !problemNumber) return null;
    if (!force && subjectiveSettingsByProblem.has(problemNumber)) {
        currentSubjectiveSettings = subjectiveSettingsByProblem.get(problemNumber);
        return currentSubjectiveSettings;
    }

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/subjective-settings/${problemNumber}`);
        if (!response.ok) {
            const message = await response.text();
            throw new Error(`Failed to load subjective settings: ${message}`);
        }
        const payload = await response.json();
        const settings = {
            problem_number: problemNumber,
            grading_mode: normalizeGradingMode(payload.grading_mode),
            buckets: normalizeSubjectiveBuckets(
                Array.isArray(payload.buckets) && payload.buckets.length > 0
                    ? payload.buckets
                    : cloneDefaultSubjectiveBuckets()
            ),
            bucket_usage: payload.bucket_usage || {},
            triaged_count: payload.triaged_count || 0,
            finalized_count: payload.finalized_count || 0,
            untriaged_count: payload.untriaged_count || 0,
            total_count: payload.total_count || 0
        };
        subjectiveSettingsByProblem.set(problemNumber, settings);
        currentSubjectiveSettings = settings;
        return settings;
    } catch (error) {
        console.error('Failed to load subjective settings:', error);
        const fallback = {
            problem_number: problemNumber,
            grading_mode: 'calculation',
            buckets: normalizeSubjectiveBuckets(cloneDefaultSubjectiveBuckets()),
            bucket_usage: {},
            triaged_count: 0,
            finalized_count: 0,
            untriaged_count: 0,
            total_count: 0
        };
        subjectiveSettingsByProblem.set(problemNumber, fallback);
        currentSubjectiveSettings = fallback;
        return fallback;
    }
}

function getCurrentSubjectiveSettings() {
    if (!currentSubjectiveSettings || Number(currentSubjectiveSettings.problem_number) !== Number(currentProblemNumber)) {
        const cached = subjectiveSettingsByProblem.get(Number(currentProblemNumber));
        if (cached) {
            currentSubjectiveSettings = cached;
        }
    }
    return currentSubjectiveSettings;
}

function applyLocalSubjectiveStateUpdate({
    triagedCount = null,
    untriagedCount = null,
    finalizedCount = null,
    bucketUsage = null,
    previousBucketId = null,
    bucketId = null
} = {}) {
    const settings = getCurrentSubjectiveSettings();
    if (!settings || !isGroupingMode(settings.grading_mode)) {
        return;
    }

    settings.triaged_count = toNonNegativeNumber(
        triagedCount,
        settings.triaged_count
    );
    settings.untriaged_count = toNonNegativeNumber(
        untriagedCount,
        settings.untriaged_count
    );
    settings.finalized_count = toNonNegativeNumber(
        finalizedCount,
        settings.finalized_count
    );

    if (bucketUsage && typeof bucketUsage === 'object') {
        settings.bucket_usage = { ...bucketUsage };
    } else {
        const usage = { ...(settings.bucket_usage || {}) };
        if (previousBucketId && previousBucketId !== bucketId) {
            usage[previousBucketId] = Math.max(
                0,
                toNonNegativeNumber(usage[previousBucketId], 0) - 1
            );
        }
        if (bucketId && previousBucketId !== bucketId) {
            usage[bucketId] = toNonNegativeNumber(usage[bucketId], 0) + 1;
        }
        settings.bucket_usage = usage;
    }

    if (currentProblem && isGroupingMode(currentProblem.grading_mode)) {
        currentProblem.subjective_triaged_count = settings.triaged_count;
        currentProblem.subjective_untriaged_count = settings.untriaged_count;
    }

    subjectiveSettingsByProblem.set(Number(currentProblemNumber), settings);
    currentSubjectiveSettings = settings;
    renderSubjectiveBucketFilter();
    renderSubjectiveBucketHistogram();
    updateSubjectiveFinalizeButton();
    refreshOverallProgressFromCachedStats();
}


function renderSubjectiveBucketFilter() {
    const select = document.getElementById('subjective-view-filter');
    const settings = getCurrentSubjectiveSettings();
    if (!select || !settings) return;

    const previous = activeSubjectiveBucketFilter || '';
    select.innerHTML = '';

    const allOption = document.createElement('option');
    allOption.value = '';
    allOption.textContent = 'All (normal flow)';
    select.appendChild(allOption);

    const usageMap = settings.bucket_usage || {};
    if (isTagMode(settings.grading_mode)) {
        const entries = Object.entries(usageMap)
            .filter(([, count]) => Number(count || 0) > 0)
            .sort((a, b) => Number(b[1] || 0) - Number(a[1] || 0));
        entries.forEach(([signature, count]) => {
            const option = document.createElement('option');
            option.value = signature;
            option.textContent = `${formatTagSignatureLabel(signature, settings)} (${Number(count || 0)})`;
            select.appendChild(option);
        });
    } else {
        settings.buckets.forEach((bucket) => {
            const usage = Number(usageMap[bucket.id] || 0);
            if (usage <= 0) return;
            const option = document.createElement('option');
            option.value = bucket.id;
            option.textContent = `${bucket.label} (${usage})`;
            select.appendChild(option);
        });
    }

    const hasPrevious = [...select.options].some((opt) => opt.value === previous);
    activeSubjectiveBucketFilter = hasPrevious ? previous : '';
    select.value = activeSubjectiveBucketFilter;
}

function renderSubjectiveBucketHistogram() {
    const container = document.getElementById('subjective-bucket-histogram');
    const settings = getCurrentSubjectiveSettings();
    if (!container || !settings || !isGroupingMode(settings.grading_mode)) {
        if (container) container.innerHTML = '';
        return;
    }

    const tagMode = isTagMode(settings.grading_mode);
    const buckets = settings.buckets || [];
    const usage = settings.bucket_usage || {};
    const triagedTotal = Math.max(Number(settings.triaged_count || 0), 0);
    const untriaged = Math.max(Number(settings.untriaged_count || 0), 0);
    const rows = [];

    if (tagMode) {
        const tagUsage = {};
        Object.entries(usage).forEach(([signature, count]) => {
            const numericCount = Number(count || 0);
            if (numericCount <= 0) return;
            parseTagSignature(signature).forEach((tagId) => {
                tagUsage[tagId] = Number(tagUsage[tagId] || 0) + numericCount;
            });
        });
        buckets.forEach((bucket) => {
            rows.push({
                id: bucket.id,
                label: bucket.label,
                color: getBucketColor(bucket),
                count: Number(tagUsage[bucket.id] || 0),
                selected: selectedSubjectiveTagIds.has(bucket.id)
            });
        });
    } else {
        buckets.forEach((bucket) => {
            rows.push({
                id: bucket.id,
                label: bucket.label,
                color: getBucketColor(bucket),
                count: Number(usage[bucket.id] || 0),
                selected: selectedSubjectiveBucketId === bucket.id
            });
        });
    }
    const maxBucketCount = Math.max(1, ...rows.map((row) => row.count));
    const canAssignFromHistogram = Boolean(currentProblem && !currentProblem.graded);

    container.innerHTML = '';

    const title = document.createElement('div');
    title.style.cssText = 'font-size: 12px; color: var(--gray-700); margin-bottom: 6px; font-weight: 600;';
    if (tagMode) {
        title.textContent = canAssignFromHistogram
            ? 'Tag Distribution (click row to toggle)'
            : 'Tag Distribution (triaged responses)';
    } else {
        title.textContent = canAssignFromHistogram
            ? 'Bucket Distribution (click row to assign)'
            : 'Bucket Distribution (triaged responses)';
    }
    container.appendChild(title);

    rows.forEach((rowData) => {
        const count = Number(rowData.count || 0);
        const relativePct = (count / maxBucketCount) * 100;
        const sharePct = triagedTotal > 0 ? (count / triagedTotal) * 100 : 0;

        const row = document.createElement('div');
        row.className = 'subjective-histogram-row';
        if (canAssignFromHistogram) {
            row.classList.add('clickable');
        }
        if (rowData.selected) {
            row.classList.add('selected');
        }
        row.dataset.bucketId = rowData.id;

        const label = document.createElement('div');
        label.textContent = `${rowData.label} (${sharePct.toFixed(0)}%)`;

        const track = document.createElement('div');
        track.className = 'subjective-histogram-track';
        const fill = document.createElement('div');
        fill.className = 'subjective-histogram-fill';
        fill.style.width = `${Math.max(0, Math.min(100, relativePct))}%`;
        fill.style.background = rowData.color;
        track.appendChild(fill);

        const value = document.createElement('div');
        value.style.textAlign = 'right';
        value.textContent = String(count);

        row.appendChild(label);
        row.appendChild(track);
        row.appendChild(value);

        if (canAssignFromHistogram) {
            row.onclick = async () => {
                if (tagMode) {
                    if (selectedSubjectiveTagIds.has(rowData.id)) {
                        selectedSubjectiveTagIds.delete(rowData.id);
                    } else {
                        selectedSubjectiveTagIds.add(rowData.id);
                    }
                    renderSubjectiveBucketHistogram();
                    return;
                }
                selectedSubjectiveBucketId = rowData.id;
                renderSubjectiveBucketHistogram();
                await submitSubjectiveTriage({ triggeredByBucketClick: true });
            };
        }

        container.appendChild(row);
    });

    if (untriaged > 0) {
        const remaining = document.createElement('div');
        remaining.style.cssText = 'margin-top: 4px; font-size: 12px; color: var(--gray-700);';
        const estimatedBlank = getEstimatedRemainingBlankCount();
        if (estimatedBlank > 0) {
            remaining.textContent = `Remaining untriaged: ${untriaged} (est. blank: ${estimatedBlank})`;
        } else {
            remaining.textContent = `Remaining untriaged: ${untriaged}`;
        }
        container.appendChild(remaining);
    }
}

function renderSubjectiveBucketEditor() {
    const editor = document.getElementById('subjective-bucket-editor');
    const settings = getCurrentSubjectiveSettings();
    if (!editor || !settings) return;

    const problemNumber = Number(currentProblemNumber);
    const draftBuckets = subjectiveBucketDraftByProblem.get(problemNumber) || [];
    const isTag = isTagMode(settings.grading_mode);
    editor.innerHTML = '';

    if (draftBuckets.length === 0) {
        const emptyState = document.createElement('div');
        emptyState.style.cssText = 'padding: 10px; border: 1px dashed var(--gray-300); border-radius: 6px; font-size: 13px; color: var(--gray-700);';
        emptyState.textContent = isTag
            ? 'No tags configured in this draft yet. Use "+ Add Tag" or "Reset to Defaults".'
            : 'No buckets configured in this draft yet. Use "+ Add Bucket" or "Reset to Defaults".';
        editor.appendChild(emptyState);
        return;
    }

    draftBuckets.forEach((bucket, index) => {
        const row = document.createElement('div');
        row.className = 'subjective-bucket-row';
        row.dataset.bucketId = bucket.id;

        const labelInput = document.createElement('input');
        labelInput.type = 'text';
        labelInput.value = bucket.label || '';
        labelInput.placeholder = isTag ? 'Tag label' : 'Bucket label';
        labelInput.oninput = (event) => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft || !draft[index]) return;
            draft[index].label = event.target.value;
        };

        const colorInput = document.createElement('input');
        colorInput.type = 'text';
        colorInput.value = getBucketColor(bucket, index + 1);
        colorInput.placeholder = '#hex color';
        colorInput.oninput = (event) => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft || !draft[index]) return;
            const value = (event.target.value || '').trim();
            draft[index].color = value || null;
        };

        const controls = document.createElement('div');
        controls.style.display = 'flex';
        controls.style.gap = '4px';
        controls.style.justifyContent = 'flex-end';

        const moveUpBtn = document.createElement('button');
        moveUpBtn.type = 'button';
        moveUpBtn.className = 'btn btn-secondary btn-small';
        moveUpBtn.textContent = 'Up';
        moveUpBtn.disabled = index === 0;
        moveUpBtn.onclick = () => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft || index === 0) return;
            const movedBucket = draft.splice(index, 1)[0];
            draft.splice(index - 1, 0, movedBucket);
            renderSubjectiveBucketEditor();
        };

        const moveDownBtn = document.createElement('button');
        moveDownBtn.type = 'button';
        moveDownBtn.className = 'btn btn-secondary btn-small';
        moveDownBtn.textContent = 'Down';
        moveDownBtn.disabled = index === draftBuckets.length - 1;
        moveDownBtn.onclick = () => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft || index >= draft.length - 1) return;
            const movedBucket = draft.splice(index, 1)[0];
            draft.splice(index + 1, 0, movedBucket);
            renderSubjectiveBucketEditor();
        };

        const removeBtn = document.createElement('button');
        removeBtn.type = 'button';
        removeBtn.className = 'btn btn-secondary btn-small';
        removeBtn.textContent = 'Remove';
        removeBtn.onclick = () => {
            const draft = subjectiveBucketDraftByProblem.get(problemNumber);
            if (!draft) return;
            draft.splice(index, 1);
            renderSubjectiveBucketEditor();
        };

        controls.appendChild(moveUpBtn);
        controls.appendChild(moveDownBtn);
        controls.appendChild(removeBtn);

        row.appendChild(labelInput);
        row.appendChild(colorInput);
        row.appendChild(controls);
        editor.appendChild(row);
    });
}

function buildBucketDraftFromSettings(problemNumber = Number(currentProblemNumber)) {
    const settings = subjectiveSettingsByProblem.get(problemNumber) || getCurrentSubjectiveSettings();
    let sourceBuckets = [];
    if (Array.isArray(settings?.buckets) && settings.buckets.length > 0) {
        sourceBuckets = settings.buckets;
    } else {
        sourceBuckets = cloneDefaultSubjectiveBuckets();
    }
    const draftBuckets = normalizeSubjectiveBuckets(sourceBuckets).map((bucket) => ({ ...bucket }));
    subjectiveBucketDraftByProblem.set(problemNumber, draftBuckets);
    return draftBuckets;
}

function buildDefaultBucketDraft(problemNumber = Number(currentProblemNumber)) {
    const draftBuckets = normalizeSubjectiveBuckets(cloneDefaultSubjectiveBuckets())
        .map((bucket) => ({ ...bucket }));
    subjectiveBucketDraftByProblem.set(problemNumber, draftBuckets);
    return draftBuckets;
}

function openSubjectiveBucketDialog() {
    const settings = getCurrentSubjectiveSettings();
    if (!settings) return;

    const problemNumber = Number(currentProblemNumber);
    if (!subjectiveBucketDraftByProblem.has(problemNumber)) {
        buildBucketDraftFromSettings(problemNumber);
    }
    activeSubjectiveBucketEditorProblemNumber = problemNumber;
    renderSubjectiveBucketEditor();

    const title = document.getElementById('subjective-bucket-dialog-title');
    if (title) {
        title.textContent = isTagMode(settings.grading_mode)
            ? `Manage Tags (Problem ${problemNumber})`
            : `Manage Buckets (Problem ${problemNumber})`;
    }

    const dialog = document.getElementById('subjective-bucket-dialog');
    if (dialog) {
        dialog.style.display = 'flex';
    }
}

function closeSubjectiveBucketDialog(options = {}) {
    const { discardDraft = false } = options;
    const problemNumber = Number(activeSubjectiveBucketEditorProblemNumber || currentProblemNumber);
    if (discardDraft && problemNumber) {
        subjectiveBucketDraftByProblem.delete(problemNumber);
    }
    activeSubjectiveBucketEditorProblemNumber = null;
    const dialog = document.getElementById('subjective-bucket-dialog');
    if (dialog) {
        dialog.style.display = 'none';
    }
}

function collectBucketsFromEditor() {
    const problemNumber = Number(currentProblemNumber);
    const draft = subjectiveBucketDraftByProblem.get(problemNumber);
    if (!draft) return [];

    const usedIds = new Set();
    return draft.map((bucket, idx) => {
        const label = (bucket?.label || '').trim();
        let bucketId = (bucket?.id || '').trim();
        if (!bucketId) {
            bucketId = sanitizeSubjectiveBucketId(label, idx + 1);
        }
        while (usedIds.has(bucketId)) {
            bucketId = `${bucketId}_${idx + 1}`;
        }
        usedIds.add(bucketId);
        const bucketColor = getBucketColor(
            { id: bucketId, label: label || `Bucket ${idx + 1}`, color: (bucket?.color || '').trim() || null },
            idx + 1
        );
        return {
            id: bucketId,
            label: label || `Bucket ${idx + 1}`,
            color: bucketColor
        };
    });
}

function syncSubjectiveBucketsFromEditor() {
    const problemNumber = Number(currentProblemNumber);
    const normalized = collectBucketsFromEditor();
    if (!normalized.length) return;
    subjectiveBucketDraftByProblem.set(
        problemNumber,
        normalized.map((bucket) => ({ ...bucket }))
    );
}

async function saveSubjectiveSettings() {
    const settings = getCurrentSubjectiveSettings();
    if (!settings || !currentSession || !currentProblemNumber) return;

    const problemNumber = Number(currentProblemNumber);
    const hasDraft = subjectiveBucketDraftByProblem.has(problemNumber);
    syncSubjectiveBucketsFromEditor();
    let buckets = collectBucketsFromEditor();
    // When switching into subjective mode, the editor may not be rendered yet.
    // Fall back to in-memory settings/defaults so mode toggle can persist cleanly.
    if (buckets.length === 0) {
        if (!hasDraft && Array.isArray(settings.buckets) && settings.buckets.length > 0) {
            buckets = normalizeSubjectiveBuckets(settings.buckets);
        } else if (!hasDraft && isGroupingMode(settings.grading_mode)) {
            buckets = normalizeSubjectiveBuckets(cloneDefaultSubjectiveBuckets());
        }
    }
    if (buckets.length === 0 && isGroupingMode(settings.grading_mode)) {
        alert('At least one bucket/tag is required in subjective or tag mode. Open "Manage Buckets" to add one.');
        return;
    }

    const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/subjective-settings`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            problem_number: Number(currentProblemNumber),
            grading_mode: settings.grading_mode,
            buckets
        })
    });

    let payload = null;
    try {
        payload = await response.json();
    } catch (_error) {
        payload = null;
    }

    if (!response.ok) {
        throw new Error(payload?.detail || 'Failed to save subjective settings');
    }

    const updated = {
        problem_number: Number(currentProblemNumber),
        grading_mode: normalizeGradingMode(payload.grading_mode || settings.grading_mode),
        buckets: normalizeSubjectiveBuckets(payload.buckets || buckets),
        bucket_usage: payload.bucket_usage || {},
        triaged_count: payload.triaged_count || 0,
        finalized_count: payload.finalized_count || 0,
        untriaged_count: payload.untriaged_count || 0,
        total_count: payload.total_count || settings.total_count || 0
    };
    subjectiveSettingsByProblem.set(Number(currentProblemNumber), updated);
    currentSubjectiveSettings = updated;
    subjectiveBucketDraftByProblem.delete(Number(currentProblemNumber));

    if (selectedSubjectiveBucketId && !updated.buckets.some((b) => b.id === selectedSubjectiveBucketId)) {
        selectedSubjectiveBucketId = null;
    }
    renderSubjectiveBucketEditor();
    renderSubjectiveBucketFilter();
    renderSubjectiveBucketHistogram();
    updateSubjectiveFinalizeButton();
}

function applyGradingModeUI() {
    const settings = getCurrentSubjectiveSettings();
    const mode = settings?.grading_mode || 'calculation';
    const gradingModeSelect = document.getElementById('grading-mode-select');
    const calculationRow = document.getElementById('calculation-input-row');
    const subjectivePanel = document.getElementById('subjective-grading-panel');
    const subjectiveModeHelp = document.getElementById('subjective-mode-help');
    const manageBucketsBtn = document.getElementById('subjective-manage-buckets-btn');
    const addBucketBtn = document.getElementById('subjective-add-bucket-btn');
    const resetDefaultsBtn = document.getElementById('subjective-reset-default-buckets-btn');
    const clearBucketsBtn = document.getElementById('subjective-clear-buckets-btn');
    const submitGradeBtn = document.getElementById('submit-grade-btn');
    const subjectiveAssignBtn = document.getElementById('subjective-assign-btn');
    const subjectiveClearBtn = document.getElementById('subjective-clear-btn');
    const subjectiveFinalizeBtn = document.getElementById('subjective-finalize-btn');
    const subjectiveReopenBtn = document.getElementById('subjective-reopen-btn');

    const isGrouping = isGroupingMode(mode);
    const tagMode = isTagMode(mode);
    if (gradingModeSelect) {
        gradingModeSelect.value = mode;
    }
    if (calculationRow) {
        calculationRow.style.display = isGrouping ? 'none' : 'flex';
    }
    if (subjectivePanel) {
        subjectivePanel.style.display = isGrouping ? 'block' : 'none';
    }
    if (subjectiveModeHelp) {
        subjectiveModeHelp.textContent = tagMode
            ? 'Select one or more tags, then apply and move to the next response. Scores are assigned later.'
            : 'Sort this response into a bucket first. Scores are assigned later.';
    }
    if (manageBucketsBtn) {
        manageBucketsBtn.textContent = tagMode ? 'Manage Tags' : 'Manage Buckets';
    }
    if (addBucketBtn) {
        addBucketBtn.textContent = tagMode ? '+ Add Tag' : '+ Add Bucket';
    }
    if (resetDefaultsBtn) {
        resetDefaultsBtn.textContent = tagMode ? 'Reset Tags to Defaults' : 'Reset Buckets to Defaults';
    }
    if (clearBucketsBtn) {
        clearBucketsBtn.textContent = tagMode ? 'Clear Tags' : 'Clear Buckets';
    }
    if (submitGradeBtn) {
        submitGradeBtn.style.display = isGrouping ? 'none' : 'inline-block';
    }
    if (subjectiveAssignBtn) {
        subjectiveAssignBtn.style.display = isGrouping ? 'inline-block' : 'none';
        subjectiveAssignBtn.textContent = tagMode ? 'Apply Tags & Next' : 'Assign Bucket & Next';
    }
    if (subjectiveClearBtn) {
        subjectiveClearBtn.style.display = isGrouping ? 'inline-block' : 'none';
        subjectiveClearBtn.textContent = tagMode ? 'Clear Tags' : 'Clear Bucket';
    }
    if (subjectiveFinalizeBtn && !isGrouping) {
        subjectiveFinalizeBtn.style.display = 'none';
    }
    if (subjectiveReopenBtn && !isGrouping) {
        subjectiveReopenBtn.style.display = 'none';
    }
    if (subjectiveFinalizeBtn && isGrouping) {
        subjectiveFinalizeBtn.textContent = tagMode ? 'Finalize Tag Scores' : 'Finalize Subjective Scores';
    }

    if (isGrouping) {
        renderSubjectiveBucketFilter();
        renderSubjectiveBucketHistogram();
        renderSubjectiveBucketEditor();
    }
    updateSubjectiveFinalizeButton();
}

function updateSubjectiveFinalizeButton() {
    const finalizeBtn = document.getElementById('subjective-finalize-btn');
    const reopenBtn = document.getElementById('subjective-reopen-btn');
    const settings = getCurrentSubjectiveSettings();
    if (!finalizeBtn || !reopenBtn) return;

    if (!settings || !isGroupingMode(settings.grading_mode)) {
        finalizeBtn.style.display = 'none';
        finalizeBtn.disabled = true;
        finalizeBtn.title = '';
        reopenBtn.style.display = 'none';
        reopenBtn.disabled = true;
        reopenBtn.title = '';
        return;
    }

    const untriagedCount = Number(settings.untriaged_count || 0);
    const triagedCount = Number(settings.triaged_count || 0);
    const finalizedCount = Number(settings.finalized_count || 0);
    const canFinalize = untriagedCount === 0 && triagedCount > 0;
    const canReopen = finalizedCount > 0;
    const tagMode = isTagMode(settings.grading_mode);

    finalizeBtn.style.display = canFinalize ? 'inline-block' : 'none';
    finalizeBtn.disabled = !canFinalize;
    finalizeBtn.textContent = tagMode ? 'Finalize Tag Scores' : 'Finalize Subjective Scores';
    if (untriagedCount > 0) {
        finalizeBtn.title = tagMode
            ? `${untriagedCount} responses still need tag assignments`
            : `${untriagedCount} responses still need bucket assignments`;
    } else if (triagedCount === 0) {
        finalizeBtn.title = 'No triaged responses to finalize';
    } else {
        finalizeBtn.title = '';
    }

    reopenBtn.style.display = canReopen ? 'inline-block' : 'none';
    reopenBtn.disabled = !canReopen;
    reopenBtn.textContent = `${tagMode ? 'Adjust Tag Scores' : 'Adjust Bucket Scores'} (P${currentProblemNumber})`;
    if (canReopen) {
        reopenBtn.title = `${finalizedCount} finalized responses can be rescored`;
    } else {
        reopenBtn.title = '';
    }
}

async function submitSubjectiveTriage(options = {}) {
    if (!currentProblem) return;
    const mode = getCurrentSubjectiveSettings()?.grading_mode;
    if (!isGroupingMode(mode)) {
        alert('Grouping mode is not enabled for this problem.');
        return;
    }
    if (subjectiveAssignInFlight) {
        return;
    }
    const tagMode = isTagMode(mode);
    const selectedTagIds = tagMode ? normalizeTagIds(Array.from(selectedSubjectiveTagIds)) : [];
    if (tagMode) {
        if (selectedTagIds.length === 0) {
            alert('Select at least one tag before applying.');
            return;
        }
    } else if (!selectedSubjectiveBucketId) {
        alert('Select a bucket before assigning.');
        return;
    }

    const notes = document.getElementById('subjective-notes-input').value.trim();
    const previousBucketId = currentProblem.subjective_bucket_id || null;
    const resolvedBucketId = tagMode
        ? buildTagSignature(selectedTagIds)
        : selectedSubjectiveBucketId;
    const assignBtn = document.getElementById('subjective-assign-btn');
    const originalText = assignBtn.textContent;
    subjectiveAssignInFlight = true;
    assignBtn.disabled = true;
    assignBtn.textContent = options.triggeredByBucketClick
        ? 'Applying...'
        : (tagMode ? 'Applying Tags...' : 'Assigning...');

    try {
        const body = {
            notes: notes || null
        };
        if (tagMode) {
            body.tag_ids = selectedTagIds;
        } else {
            body.bucket_id = resolvedBucketId;
        }
        const response = await fetch(`${API_BASE}/problems/${currentProblem.id}/subjective-triage`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        });
        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }

        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to assign subjective bucket');
        }
        const appliedBucketId = payload?.bucket_id || resolvedBucketId;

        applyLocalSubjectiveStateUpdate({
            triagedCount: payload?.triaged_count,
            untriagedCount: payload?.untriaged_count,
            finalizedCount: payload?.finalized_count,
            bucketUsage: payload?.bucket_usage,
            previousBucketId,
            bucketId: appliedBucketId
        });
        currentProblem.subjective_bucket_id = appliedBucketId;
        currentProblem.subjective_notes = notes || '';
        currentProblem.subjective_triaged = true;
        if (tagMode) {
            selectedSubjectiveTagIds = new Set(parseTagSignature(appliedBucketId));
        } else {
            selectedSubjectiveBucketId = appliedBucketId;
        }

        await loadNextProblem();
    } catch (error) {
        console.error('Failed to assign subjective bucket:', error);
        alert(error.message || 'Failed to assign subjective bucket');
    } finally {
        subjectiveAssignInFlight = false;
        assignBtn.disabled = false;
        assignBtn.textContent = originalText;
    }
}

async function clearSubjectiveTriage() {
    if (!currentProblem) return;
    if (!isGroupingMode(getCurrentSubjectiveSettings()?.grading_mode)) {
        return;
    }

    const clearBtn = document.getElementById('subjective-clear-btn');
    const originalText = clearBtn.textContent;
    const previousBucketId = currentProblem.subjective_bucket_id || null;
    clearBtn.disabled = true;
    clearBtn.textContent = 'Clearing...';
    try {
        const response = await fetch(`${API_BASE}/problems/${currentProblem.id}/subjective-triage`, {
            method: 'DELETE'
        });
        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }
        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to clear subjective triage');
        }
        selectedSubjectiveBucketId = null;
        selectedSubjectiveTagIds = new Set();
        currentProblem.subjective_bucket_id = null;
        currentProblem.subjective_notes = '';
        currentProblem.subjective_triaged = false;
        document.getElementById('subjective-notes-input').value = '';
        applyLocalSubjectiveStateUpdate({
            triagedCount: payload?.triaged_count,
            untriagedCount: payload?.untriaged_count,
            finalizedCount: payload?.finalized_count,
            bucketUsage: payload?.bucket_usage,
            previousBucketId,
            bucketId: null
        });
    } catch (error) {
        console.error('Failed to clear subjective triage:', error);
        alert(error.message || 'Failed to clear subjective triage');
    } finally {
        clearBtn.disabled = false;
        clearBtn.textContent = originalText;
    }
}

function captureSubjectiveFinalizeDraft(problemNumber = Number(currentProblemNumber)) {
    if (!problemNumber) return;
    const rows = [...document.querySelectorAll('#subjective-finalize-rows .subjective-finalize-row')];
    if (rows.length === 0) return;

    const draft = {};
    let hasValues = false;
    rows.forEach((row) => {
        const bucketId = row.dataset.bucketId;
        if (!bucketId) return;
        const scoreInput = row.querySelector('.subjective-finalize-score');
        const feedbackInput = row.querySelector('.subjective-finalize-feedback');
        const score = (scoreInput?.value || '').trim();
        const feedback = (feedbackInput?.value || '').trim();
        draft[bucketId] = { score, feedback };
        if (score || feedback) {
            hasValues = true;
        }
    });

    if (hasValues) {
        subjectiveFinalizeDraftByProblem.set(Number(problemNumber), draft);
    } else {
        subjectiveFinalizeDraftByProblem.delete(Number(problemNumber));
    }
}

function restoreSubjectiveFinalizeDraft(problemNumber = Number(currentProblemNumber)) {
    const draft = subjectiveFinalizeDraftByProblem.get(Number(problemNumber));
    if (!draft) return;

    const rows = [...document.querySelectorAll('#subjective-finalize-rows .subjective-finalize-row')];
    rows.forEach((row) => {
        const bucketId = row.dataset.bucketId;
        const bucketDraft = draft[bucketId];
        if (!bucketDraft) return;
        const scoreInput = row.querySelector('.subjective-finalize-score');
        const feedbackInput = row.querySelector('.subjective-finalize-feedback');
        if (scoreInput) {
            scoreInput.value = bucketDraft.score || '';
        }
        if (feedbackInput) {
            feedbackInput.value = bucketDraft.feedback || '';
        }
    });
}

function clearSubjectiveFinalizeDraft(problemNumber = Number(currentProblemNumber)) {
    subjectiveFinalizeDraftByProblem.delete(Number(problemNumber));
}

function closeSubjectiveFinalizeDialog(options = {}) {
    const { preserveDraft = true } = options;
    if (preserveDraft) {
        captureSubjectiveFinalizeDraft();
    }
    const dialog = document.getElementById('subjective-finalize-dialog');
    if (dialog) {
        dialog.style.display = 'none';
    }
}

async function openRandomBucketSample(bucketId) {
    if (!currentSession || !currentProblemNumber || !bucketId) return;
    try {
        const response = await fetch(
            `${API_BASE}/problems/${currentSession.id}/${currentProblemNumber}/bucket/${encodeURIComponent(bucketId)}/sample`
        );
        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }
        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to load bucket sample');
        }

        captureSubjectiveFinalizeDraft(Number(currentProblemNumber));
        closeSubjectiveFinalizeDialog();
        currentProblem = payload;
        activeSubjectiveBucketFilter = bucketId;
        invalidateNextProblemPrefetch();
        await loadSubjectiveSettings(currentProblemNumber);
        const filter = document.getElementById('subjective-view-filter');
        if (filter) {
            renderSubjectiveBucketFilter();
            filter.value = bucketId;
        }
        addToHistory(currentProblem);
        displayCurrentProblem();
    } catch (error) {
        console.error('Failed to load bucket sample:', error);
        alert(error.message || 'Failed to load bucket sample');
    }
}

async function submitSubjectiveReopen(options = {}) {
    if (!currentSession || !currentProblemNumber) return;
    const targetProblemNumber = Number(currentProblemNumber);
    const mode = getCurrentSubjectiveSettings()?.grading_mode;
    const modeLabel = isTagMode(mode) ? 'tag' : 'subjective';

    const { openFinalizeDialog = false } = options;
    const confirmMessage = openFinalizeDialog
        ? `Adjust finalized scores for Problem ${targetProblemNumber}?\n\nThis keeps ${isTagMode(mode) ? 'tag assignments' : 'bucket assignments'}, clears current scores/feedback, and opens the scoring dialog.`
        : `Reopen ${modeLabel} scores for Problem ${targetProblemNumber}?\n\nThis will clear current scores/feedback and return responses to triaged state.`;

    if (!confirm(confirmMessage)) {
        return;
    }

    const reopenBtn = document.getElementById('subjective-reopen-btn');
    reopenBtn.disabled = true;
    reopenBtn.textContent = openFinalizeDialog ? 'Preparing...' : 'Reopening...';

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/subjective-reopen`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                problem_number: targetProblemNumber
            })
        });
        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }
        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to reopen subjective scores');
        }

        currentProblemNumber = targetProblemNumber;
        const problemSelect = document.getElementById('problem-select');
        if (problemSelect) {
            problemSelect.value = String(targetProblemNumber);
        }
        await loadSubjectiveSettings(targetProblemNumber, true);
        await updateOverallProgress();
        invalidateNextProblemPrefetch();
        await loadProblemOrMostRecent();
        if (openFinalizeDialog) {
            await openSubjectiveFinalizeDialog();
            showNotification(`Ready to rescore ${payload.reopened_count || 0} responses for Problem ${targetProblemNumber}.`);
        } else {
            showNotification(`Reopened ${payload.reopened_count || 0} responses for Problem ${targetProblemNumber}.`);
        }
    } catch (error) {
        console.error('Failed to reopen subjective scores:', error);
        alert(error.message || 'Failed to reopen subjective scores');
    } finally {
        updateSubjectiveFinalizeButton();
    }
}

function renderSubjectiveFinalizeRows(settings) {
    const summary = document.getElementById('subjective-finalize-summary');
    const rowsContainer = document.getElementById('subjective-finalize-rows');
    if (!summary || !rowsContainer) return [];

    const tagMode = isTagMode(settings?.grading_mode);
    const bucketUsage = settings?.bucket_usage || {};
    const activeBuckets = tagMode
        ? Object.entries(bucketUsage)
            .filter(([, count]) => Number(count || 0) > 0)
            .sort((a, b) => Number(b[1] || 0) - Number(a[1] || 0))
            .map(([bucket_id]) => ({
                id: bucket_id,
                label: formatTagSignatureLabel(bucket_id, settings),
                color: null
            }))
        : (settings?.buckets || []).filter((bucket) => Number(bucketUsage[bucket.id] || 0) > 0);
    const maxPoints = getCurrentProblemMaxPoints();

    summary.textContent = `Problem ${currentProblemNumber}: ${settings?.triaged_count || 0} triaged response(s), ${activeBuckets.length} active ${tagMode ? 'signature(s)' : 'bucket(s)'}, max points ${maxPoints}.`;
    rowsContainer.innerHTML = '';

    activeBuckets.forEach((bucket) => {
        const count = Number(bucketUsage[bucket.id] || 0);
        const row = document.createElement('div');
        row.className = 'subjective-finalize-row';
        row.dataset.bucketId = bucket.id;

        const label = document.createElement('div');
        label.style.paddingTop = '6px';
        label.innerHTML = `<strong>${bucket.label}</strong><div style="font-size: 12px; color: var(--gray-700);">${count} responses</div>`;
        const sampleBtn = document.createElement('button');
        sampleBtn.type = 'button';
        sampleBtn.className = 'btn btn-secondary btn-small';
        sampleBtn.style.marginTop = '6px';
        sampleBtn.textContent = 'View Sample';
        sampleBtn.onclick = async () => {
            await openRandomBucketSample(bucket.id);
        };
        label.appendChild(sampleBtn);

        const scoreInput = document.createElement('input');
        scoreInput.type = 'text';
        scoreInput.inputMode = 'decimal';
        scoreInput.placeholder = `Score (0-${maxPoints}) or -`;
        scoreInput.className = 'subjective-finalize-score';

        const feedbackInput = document.createElement('textarea');
        feedbackInput.rows = 2;
        feedbackInput.maxLength = 4000;
        feedbackInput.placeholder = 'Optional feedback applied to all responses in this bucket';
        feedbackInput.className = 'subjective-finalize-feedback';

        row.appendChild(label);
        row.appendChild(scoreInput);
        row.appendChild(feedbackInput);
        rowsContainer.appendChild(row);
    });

    return activeBuckets;
}

async function openSubjectiveFinalizeDialog() {
    const settings = await loadSubjectiveSettings(Number(currentProblemNumber), true);
    if (!settings || !isGroupingMode(settings.grading_mode)) {
        alert('Grouping mode is not enabled for this problem.');
        return;
    }

    const untriagedCount = Number(settings.untriaged_count || 0);
    if (untriagedCount > 0) {
        const noun = isTagMode(settings.grading_mode) ? 'tags' : 'buckets';
        alert(`Assign ${noun} to all responses before finalizing. ${untriagedCount} responses remain untriaged.`);
        return;
    }

    const activeBuckets = renderSubjectiveFinalizeRows(settings);
    if (activeBuckets.length === 0) {
        alert('No triaged responses remain to finalize for this problem.');
        return;
    }

    restoreSubjectiveFinalizeDraft(Number(currentProblemNumber));
    document.getElementById('subjective-finalize-dialog').style.display = 'flex';
}

function collectSubjectiveFinalizePayload() {
    const rows = [...document.querySelectorAll('#subjective-finalize-rows .subjective-finalize-row')];
    const maxPoints = getCurrentProblemMaxPoints();
    const settings = getCurrentSubjectiveSettings();
    const tagMode = isTagMode(settings?.grading_mode);

    const bucketScores = rows.map((row) => {
        const bucketId = row.dataset.bucketId;
        const bucketLabel = tagMode
            ? formatTagSignatureLabel(bucketId, settings)
            : bucketId;
        const scoreInput = row.querySelector('.subjective-finalize-score');
        const feedbackInput = row.querySelector('.subjective-finalize-feedback');
        const scoreText = (scoreInput?.value || '').trim();
        const isBlankScore = scoreText === '-';
        const score = parseFloat(scoreText);
        if (!scoreText || (!isBlankScore && Number.isNaN(score))) {
            throw new Error(`Enter a numeric score or '-' for "${bucketLabel}".`);
        }
        if (!isBlankScore && (score < 0 || score > maxPoints)) {
            throw new Error(`Score for "${bucketLabel}" must be between 0 and ${maxPoints}.`);
        }
        return {
            bucket_id: bucketId,
            score: isBlankScore ? '-' : score,
            feedback: (feedbackInput?.value || '').trim() || null
        };
    });

    return bucketScores;
}

async function submitSubjectiveFinalize() {
    if (!currentSession || !currentProblemNumber) return;
    const targetProblemNumber = Number(currentProblemNumber);
    const mode = getCurrentSubjectiveSettings()?.grading_mode;
    const modeLabel = isTagMode(mode) ? 'tag' : 'subjective';

    let bucketScores;
    try {
        bucketScores = collectSubjectiveFinalizePayload();
    } catch (error) {
        alert(error.message || 'Please fill all bucket scores.');
        return;
    }

    if (!confirm(`Apply ${modeLabel} scores for Problem ${targetProblemNumber}? This will mark all triaged responses as graded.`)) {
        return;
    }

    const confirmBtn = document.getElementById('subjective-finalize-confirm-btn');
    const originalText = confirmBtn.textContent;
    confirmBtn.disabled = true;
    confirmBtn.textContent = 'Applying...';

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/subjective-finalize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                problem_number: targetProblemNumber,
                bucket_scores: bucketScores
            })
        });

        let payload = null;
        try {
            payload = await response.json();
        } catch (_error) {
            payload = null;
        }

        if (!response.ok) {
            throw new Error(payload?.detail || 'Failed to finalize subjective scores');
        }

        clearSubjectiveFinalizeDraft(targetProblemNumber);
        closeSubjectiveFinalizeDialog({ preserveDraft: false });
        invalidateNextProblemPrefetch();
        await loadSubjectiveSettings(targetProblemNumber, true);
        await updateOverallProgress();
        updateSubjectiveFinalizeButton();
        await loadNextProblem();
        showNotification(`Finalized ${payload.graded_count || 0} responses for Problem ${targetProblemNumber}.`);
    } catch (error) {
        console.error('Failed to finalize subjective scores:', error);
        alert(error.message || 'Failed to finalize subjective scores');
    } finally {
        confirmBtn.disabled = false;
        confirmBtn.textContent = originalText;
    }
}
