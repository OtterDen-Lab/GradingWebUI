// Canvas target selection, finalize/upload dialog, finalization progress
// stream, and session/feedback exports.

const finalizeUploadState = {
    stats: null,
    canvasInfo: null,
    students: [],
};

async function readCanvasApiResponse(response, fallbackMessage) {
    const rawBody = await response.text();
    let payload = null;
    if (rawBody) {
        try {
            payload = JSON.parse(rawBody);
        } catch (_) {
            // Reverse proxies and unhandled server failures may return HTML or
            // plain text. Do not surface a JSON parsing error to instructors.
        }
    }
    if (!response.ok) {
        throw new Error(payload?.detail || `${fallbackMessage} (HTTP ${response.status}).`);
    }
    if (payload === null) {
        throw new Error(`${fallbackMessage}: the server returned an invalid response.`);
    }
    return payload;
}

function getCanvasTargetControls(kind = 'config') {
    if (kind === 'finalize') {
        return {
            dialog: document.getElementById('finalize-upload-dialog'),
            envSelect: document.getElementById('finalize-canvas-env-select'),
            courseSelect: document.getElementById('finalize-canvas-course-select'),
            assignmentSelect: document.getElementById('finalize-canvas-assignment-select'),
            summary: document.getElementById('finalize-canvas-target-summary'),
        };
    }

    return {
        dialog: document.getElementById('canvas-target-dialog'),
        envSelect: document.getElementById('canvas-env-select'),
        courseSelect: document.getElementById('canvas-course-select'),
        assignmentSelect: document.getElementById('canvas-assignment-select'),
        summary: null,
    };
}

async function loadCanvasCoursesFor(controls) {
    const useProd = controls.envSelect.value === 'true';

    controls.courseSelect.innerHTML = '<option value="">Loading courses...</option>';
    controls.courseSelect.disabled = true;
    controls.assignmentSelect.innerHTML = '<option value="">Select a course first</option>';
    controls.assignmentSelect.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/canvas/courses?use_prod=${useProd}`);
        const data = await readCanvasApiResponse(response, 'Failed to load Canvas courses');

        controls.courseSelect.innerHTML = '<option value="">-- Select a Course --</option>';
        data.courses.forEach(course => {
            const option = document.createElement('option');
            option.value = course.id;
            option.textContent = `${course.is_favorite ? '⭐ ' : ''}${course.name}`;
            controls.courseSelect.appendChild(option);
        });
        controls.courseSelect.disabled = false;
    } catch (error) {
        console.error('Failed to load courses:', error);
        controls.courseSelect.innerHTML = '<option value="">Failed to load courses</option>';
    }
}

async function loadCanvasAssignmentsFor(controls, courseId) {
    if (!courseId) {
        controls.assignmentSelect.innerHTML = '<option value="">Select a course first</option>';
        controls.assignmentSelect.disabled = true;
        return;
    }

    const useProd = controls.envSelect.value === 'true';
    controls.assignmentSelect.innerHTML = '<option value="">Loading assignments...</option>';
    controls.assignmentSelect.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/canvas/courses/${courseId}/assignments?use_prod=${useProd}`);
        const data = await readCanvasApiResponse(response, 'Failed to load Canvas assignments');

        controls.assignmentSelect.innerHTML = '<option value="">-- Select an Assignment --</option>';
        data.assignments.forEach(assignment => {
            const option = document.createElement('option');
            option.value = assignment.id;
            option.textContent = assignment.name;
            controls.assignmentSelect.appendChild(option);
        });
        controls.assignmentSelect.disabled = false;
    } catch (error) {
        console.error('Failed to load assignments:', error);
        controls.assignmentSelect.innerHTML = '<option value="">Failed to load assignments</option>';
    }
}

function updateFinalizeCanvasTargetSummary() {
    const controls = getCanvasTargetControls('finalize');
    const courseText = controls.courseSelect.options[controls.courseSelect.selectedIndex]?.textContent || 'No course selected';
    const assignmentText = controls.assignmentSelect.options[controls.assignmentSelect.selectedIndex]?.textContent || 'No assignment selected';
    const savedTarget = finalizeUploadState.canvasInfo;
    const matchesSavedTarget = savedTarget
        && String(savedTarget.course_id) === controls.courseSelect.value
        && String(savedTarget.assignment_id) === controls.assignmentSelect.value;
    const url = matchesSavedTarget ? (savedTarget.canvas_url || '') : '';
    controls.summary.innerHTML = `
        <div><strong>Canvas instance:</strong> ${escapeHtml(savedTarget?.configured_canvas_url || '')}</div>
        <div><strong>Course:</strong> ${courseText}</div>
        <div><strong>Assignment:</strong> ${assignmentText}</div>
        <div><strong>Canvas URL:</strong> ${url ? `<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>` : 'Will update after target is saved'}</div>
    `;
}

function setFinalizeUploadStatus(message, tone = 'info') {
    const status = document.getElementById('finalize-upload-status');
    if (!message) {
        status.style.display = 'none';
        status.textContent = '';
        return;
    }

    const palette = {
        info: { background: '#eff6ff', color: '#1d4ed8' },
        warning: { background: '#fff7ed', color: '#c2410c' },
        error: { background: '#fef2f2', color: '#b91c1c' },
    };
    const colors = palette[tone] || palette.info;
    status.style.display = 'block';
    status.style.background = colors.background;
    status.style.color = colors.color;
    status.textContent = message;
}

async function populateCanvasTargetControls(kind, info) {
    const controls = getCanvasTargetControls(kind);
    if (kind === 'config') document.getElementById('canvas-target-instance').textContent = info.configured_canvas_url;
    controls.envSelect.value = 'true';
    await loadCanvasCoursesFor(controls);
    controls.courseSelect.value = String(info.course_id);
    await loadCanvasAssignmentsFor(controls, info.course_id);
    controls.assignmentSelect.value = String(info.assignment_id);
    if (kind === 'finalize') {
        updateFinalizeCanvasTargetSummary();
    }
}

async function refreshCurrentSession() {
    const response = await fetch(`${API_BASE}/sessions/${currentSession.id}`);
    currentSession = await readCanvasApiResponse(response, 'Failed to refresh the grading session');
    updateSessionInfo();
}

async function updateCanvasConfigFromControls(kind) {
    const controls = getCanvasTargetControls(kind);
    const courseId = controls.courseSelect.value;
    const assignmentId = controls.assignmentSelect.value;
    const useProd = controls.envSelect.value === 'true';

    if (!courseId || !assignmentId) {
        throw new Error('Please select both a course and an assignment');
    }

    const canvasInfoResponse = await fetch(`${API_BASE}/sessions/${currentSession.id}/canvas-info`);
    const info = await readCanvasApiResponse(canvasInfoResponse, 'Failed to load Canvas target');
    if (!info.target_confirmed && !confirm(`Confirm this session should use ${info.configured_canvas_url} for Canvas uploads? Check the selected course, assignment, and student matches before continuing.`)) {
        throw new Error('Canvas target confirmation cancelled.');
    }

    const response = await fetch(
        `${API_BASE}/sessions/${currentSession.id}/canvas-config?course_id=${courseId}&assignment_id=${assignmentId}&use_prod=${useProd}&confirmed_canvas_url=${encodeURIComponent(info.configured_canvas_url)}`,
        { method: 'PUT' }
    );

    const result = await readCanvasApiResponse(response, 'Failed to update Canvas configuration');

    await refreshCurrentSession();

    const updatedCanvasInfoResponse = await fetch(`${API_BASE}/sessions/${currentSession.id}/canvas-info`);
    finalizeUploadState.canvasInfo = await readCanvasApiResponse(
        updatedCanvasInfoResponse, 'Failed to load the updated Canvas target');
    if (kind === 'finalize') {
        updateFinalizeCanvasTargetSummary();
    }
    return result;
}

function isFinalizeUploadableStudent(student) {
    return Boolean(student.canvas_user_id) && student.is_complete;
}

function formatFinalizeStudentScore(student) {
    const score = Number(student.total_score || 0);
    const maxPoints = Number(student.total_max_points || 0);
    if (maxPoints > 0) {
        return `${score.toFixed(2)} / ${maxPoints.toFixed(2)}`;
    }
    return score.toFixed(2);
}

function getSelectedFinalizeSubmissionIds() {
    return finalizeUploadState.students
        .filter(student => isFinalizeUploadableStudent(student) && student.selected !== false)
        .map(student => student.submission_id);
}

function updateFinalizeUploadSummary() {
    const selectedIds = getSelectedFinalizeSubmissionIds();
    const uploadable = finalizeUploadState.students.filter(isFinalizeUploadableStudent);
    const blocked = finalizeUploadState.students.length - uploadable.length;
    const summary = document.getElementById('finalize-upload-summary');
    const confirmBtn = document.getElementById('finalize-upload-confirm-btn');

    let text = `Selected ${selectedIds.length} of ${uploadable.length} uploadable students.`;
    if (blocked > 0) {
        text += ` ${blocked} student${blocked === 1 ? '' : 's'} cannot be uploaded yet.`;
    }
    summary.textContent = text;
    confirmBtn.textContent = selectedIds.length === 1
        ? 'Upload 1 Student'
        : `Upload ${selectedIds.length} Students`;
    confirmBtn.disabled = selectedIds.length === 0;
}

function renderFinalizeUploadStudents() {
    const container = document.getElementById('finalize-upload-student-list');
    container.innerHTML = '';

    if (!finalizeUploadState.students.length) {
        container.innerHTML = '<div style="color: var(--gray-700); padding: 18px; border: 1px dashed var(--gray-300); border-radius: 8px;">No students are available for this session.</div>';
        updateFinalizeUploadSummary();
        return;
    }

    finalizeUploadState.students.forEach(student => {
        const uploadable = isFinalizeUploadableStudent(student);
        if (student.selected === undefined) {
            student.selected = uploadable;
        }

        const row = document.createElement('div');
        row.style.cssText = 'border: 1px solid var(--gray-200); border-radius: 10px; padding: 12px; background: #fff;';

        const disabledReason = !student.canvas_user_id
            ? 'Not matched to a Canvas student'
            : !student.is_complete
                ? 'Grading is incomplete'
                : '';

        row.innerHTML = `
            <div style="display: flex; gap: 12px; align-items: flex-start; justify-content: space-between; flex-wrap: wrap;">
                <label class="checkbox-list-row" style="flex: 1; min-width: 260px;">
                    <input class="finalize-student-checkbox" type="checkbox" ${student.selected ? 'checked' : ''} ${uploadable ? '' : 'disabled'}>
                    <span class="checkbox-list-content">
                        <strong>${student.display_name || student.student_name || student.approximate_name || `Submission ${student.submission_id}`}</strong>
                        <div style="font-size: 13px; color: var(--gray-700); margin-top: 4px;">
                            Score: ${formatFinalizeStudentScore(student)}<br>
                            ${student.original_filename ? `File: ${student.original_filename}<br>` : ''}
                            ${student.canvas_user_id ? `Canvas ID: ${student.canvas_user_id}` : disabledReason}
                        </div>
                    </span>
                </label>
                <div style="display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end;">
                    <button type="button" class="btn btn-secondary btn-small finalize-preview-exam" ${student.has_exam_pdf ? '' : 'disabled'}>Preview Exam</button>
                    <button type="button" class="btn btn-secondary btn-small finalize-preview-feedback">Preview Feedback</button>
                </div>
            </div>
            ${disabledReason ? `<div style="margin-top: 10px; font-size: 12px; color: #b45309;">${disabledReason}</div>` : ''}
        `;

        row.querySelector('.finalize-student-checkbox').addEventListener('change', (e) => {
            student.selected = e.target.checked;
            updateFinalizeUploadSummary();
        });
        row.querySelector('.finalize-preview-exam').addEventListener('click', () => {
            openStudentExamModal(student.submission_id, student.display_name || student.student_name || 'Student');
        });
        row.querySelector('.finalize-preview-feedback').addEventListener('click', () => {
            openStudentFeedbackModal(student.submission_id, student.display_name || student.student_name || 'Student');
        });

        container.appendChild(row);
    });

    updateFinalizeUploadSummary();
}

function closeFinalizeUploadDialog() {
    document.getElementById('finalize-upload-dialog').style.display = 'none';
    setFinalizeUploadStatus('');
}

async function openFinalizeUploadDialog() {
    const dialog = document.getElementById('finalize-upload-dialog');
    dialog.style.display = 'flex';
    setFinalizeUploadStatus('Loading Canvas target and student upload preview...');

    const [statsResponse, canvasInfoResponse, scoresResponse] = await Promise.all([
        fetch(`${API_BASE}/sessions/${currentSession.id}/stats`),
        fetch(`${API_BASE}/sessions/${currentSession.id}/canvas-info`),
        fetch(`${API_BASE}/sessions/${currentSession.id}/student-scores`),
    ]);

    const [stats, canvasInfo, scoresData] = await Promise.all([
        readCanvasApiResponse(statsResponse, 'Failed to load grading statistics'),
        readCanvasApiResponse(canvasInfoResponse, 'Failed to load Canvas target'),
        readCanvasApiResponse(scoresResponse, 'Failed to load student scores'),
    ]);

    if (stats.problems_graded < stats.total_problems) {
        throw new Error(`Cannot finalize: ${stats.total_problems - stats.problems_graded} problems still ungraded. Please complete all grading first.`);
    }

    finalizeUploadState.stats = stats;
    finalizeUploadState.canvasInfo = canvasInfo;
    finalizeUploadState.students = (scoresData.students || []).map(student => ({
        ...student,
        selected: isFinalizeUploadableStudent(student),
    }));

    document.getElementById('finalize-clobber-feedback').checked = false;
    document.getElementById('finalize-suppress-feedback').checked = false;
    await populateCanvasTargetControls('finalize', canvasInfo);
    renderFinalizeUploadStudents();

    const blocked = finalizeUploadState.students.filter(student => !isFinalizeUploadableStudent(student)).length;
    if (blocked > 0) {
        setFinalizeUploadStatus(`${blocked} student${blocked === 1 ? '' : 's'} cannot be uploaded because they are not fully ready for Canvas.`, 'warning');
    } else {
        setFinalizeUploadStatus('');
    }
}

async function startFinalization(options) {
    const progressDiv = document.getElementById('finalization-progress');
    const messageDiv = document.getElementById('finalization-message');
    const progressBar = document.getElementById('finalization-progress-bar');

    progressDiv.style.display = 'block';
    messageDiv.textContent = 'Initializing finalization...';
    progressBar.style.width = '0%';
    document.getElementById('finalize-btn').disabled = true;

    const response = await fetch(`${API_BASE}/finalize/${currentSession.id}/finalize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(options),
    });

    if (!response.ok) {
        progressDiv.style.display = 'none';
        document.getElementById('finalize-btn').disabled = false;
        await readCanvasApiResponse(response, 'Finalization failed');
    }

    messageDiv.textContent = 'Starting finalization...';
    closeFinalizeUploadDialog();
    connectToFinalizationStream();
}

// Change Canvas Target button
document.getElementById('change-canvas-target-btn').onclick = async () => {
    if (!currentSession) return;
    if (currentSession.mock_roster) {
        showNotification('Mock roster sessions cannot update Canvas targets.');
        return;
    }

    const dialog = document.getElementById('canvas-target-dialog');
    dialog.style.display = 'flex';

    try {
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/canvas-info`);
        const info = await response.json();
        if (!response.ok) {
            throw new Error(info.detail || 'Failed to load current Canvas configuration');
        }
        await populateCanvasTargetControls('config', info);
    } catch (error) {
        console.error('Failed to load current Canvas config:', error);
        alert(`Failed to load current Canvas config: ${error.message}`);
    }
};

document.getElementById('canvas-env-select').onchange = () => {
    loadCanvasCoursesFor(getCanvasTargetControls('config'));
};
document.getElementById('canvas-course-select').onchange = (e) => {
    loadCanvasAssignmentsFor(getCanvasTargetControls('config'), e.target.value);
};

document.getElementById('finalize-canvas-env-select').onchange = async () => {
    const controls = getCanvasTargetControls('finalize');
    await loadCanvasCoursesFor(controls);
    updateFinalizeCanvasTargetSummary();
};
document.getElementById('finalize-canvas-course-select').onchange = async (e) => {
    const controls = getCanvasTargetControls('finalize');
    await loadCanvasAssignmentsFor(controls, e.target.value);
    updateFinalizeCanvasTargetSummary();
};
document.getElementById('finalize-canvas-assignment-select').onchange = updateFinalizeCanvasTargetSummary;

document.getElementById('cancel-canvas-target-btn').onclick = () => {
    document.getElementById('canvas-target-dialog').style.display = 'none';
};

document.getElementById('save-canvas-target-btn').onclick = async () => {
    try {
        const result = await updateCanvasConfigFromControls('config');
        alert(`Canvas target updated!\n\nCourse: ${result.course_name}\nAssignment: ${result.assignment_name}`);
        document.getElementById('canvas-target-dialog').style.display = 'none';
    } catch (error) {
        console.error('Failed to update Canvas config:', error);
        alert(error.message || 'Failed to update Canvas configuration. Please try again.');
    }
};

// Export session button
document.getElementById('export-session-btn').onclick = async () => {
    if (!currentSession) return;

    try {
        // Fetch export data
        const response = await fetch(`${API_BASE}/sessions/${currentSession.id}/export`);

        if (!response.ok) {
            throw new Error('Export failed');
        }

        // Get filename from Content-Disposition header or generate default
        const contentDisposition = response.headers.get('Content-Disposition');
        let filename = `grading_session_${currentSession.id}.json`;
        if (contentDisposition) {
            const filenameMatch = contentDisposition.match(/filename="?([^"]+)"?/);
            if (filenameMatch) {
                filename = filenameMatch[1];
            }
        }

        // Download the file
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);

        alert('Session exported successfully! Save this file to resume grading later.');

    } catch (error) {
        console.error('Export failed:', error);
        alert('Failed to export session. Please try again.');
    }
};

// Export the student-facing feedback layout with full-credit scores, default
// feedback, and explanations, without any student's grading data.
document.getElementById('export-blank-feedback-btn').onclick = async () => {
    if (!currentSession) return;

    try {
        const response = await fetch(
            `${API_BASE}/finalize/${currentSession.id}/blank-feedback-example`
        );
        if (!response.ok) {
            const error = await response.json().catch(() => ({}));
            throw new Error(error.detail || 'Export failed');
        }

        const contentDisposition = response.headers.get('Content-Disposition');
        const filenameMatch = contentDisposition?.match(/filename="?([^\"]+)"?/);
        const filename = filenameMatch?.[1] ||
            `feedback-example-session-${currentSession.id}.html`;
        const url = window.URL.createObjectURL(await response.blob());
        const link = document.createElement('a');
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.URL.revokeObjectURL(url);
    } catch (error) {
        console.error('Feedback example export failed:', error);
        alert(`Failed to export feedback example: ${error.message}`);
    }
};

document.getElementById('close-finalize-upload-btn').onclick = closeFinalizeUploadDialog;
document.getElementById('finalize-upload-cancel-btn').onclick = closeFinalizeUploadDialog;
document.getElementById('finalize-select-all-btn').onclick = () => {
    finalizeUploadState.students.forEach(student => {
        if (isFinalizeUploadableStudent(student)) {
            student.selected = true;
        }
    });
    renderFinalizeUploadStudents();
};
document.getElementById('finalize-select-none-btn').onclick = () => {
    finalizeUploadState.students.forEach(student => {
        if (isFinalizeUploadableStudent(student)) {
            student.selected = false;
        }
    });
    renderFinalizeUploadStudents();
};

document.getElementById('finalize-upload-confirm-btn').onclick = async () => {
    const confirmBtn = document.getElementById('finalize-upload-confirm-btn');
    const selectedSubmissionIds = getSelectedFinalizeSubmissionIds();
    if (!selectedSubmissionIds.length) {
        setFinalizeUploadStatus('Select at least one student to upload.', 'error');
        return;
    }

    confirmBtn.disabled = true;
    confirmBtn.textContent = 'Preparing Upload...';
    setFinalizeUploadStatus('Saving Canvas target and starting upload...');

    try {
        await updateCanvasConfigFromControls('finalize');
        await startFinalization({
            clobber_feedback: document.getElementById('finalize-clobber-feedback').checked,
            keep_previous_best: true,
            suppress_feedback: document.getElementById('finalize-suppress-feedback').checked,
            submission_ids: selectedSubmissionIds,
        });
    } catch (error) {
        console.error('Failed to start finalization:', error);
        setFinalizeUploadStatus(error.message || 'Failed to start finalization.', 'error');
        confirmBtn.disabled = false;
        updateFinalizeUploadSummary();
    }
};

// Finalize and upload to Canvas
document.getElementById('finalize-btn').onclick = async () => {
    if (!currentSession) return;
    if (currentSession.mock_roster) {
        showNotification('Mock roster sessions cannot be finalized to Canvas.');
        return;
    }

    try {
        await openFinalizeUploadDialog();
    } catch (error) {
        console.error('Failed to open finalize upload dialog:', error);
        closeFinalizeUploadDialog();
        alert('Failed to prepare finalization: ' + error.message);
    }
};

// Listen for finalization status via SSE
let finalizationEventSource = null;

function connectToFinalizationStream() {
    // Close existing connection if any
    if (finalizationEventSource) {
        finalizationEventSource.close();
    }

    const streamUrl = `${API_BASE}/finalize/${currentSession.id}/finalize-stream`;
    console.log('Connecting to finalization SSE stream:', streamUrl);

    finalizationEventSource = new EventSource(streamUrl);

    finalizationEventSource.addEventListener('connected', (e) => {
        console.log('SSE connected for finalization progress');
    });

    finalizationEventSource.addEventListener('start', (e) => {
        const data = JSON.parse(e.data);
        console.log('Finalization started:', data);
        document.getElementById('finalization-message').textContent = data.message;
    });

    finalizationEventSource.addEventListener('progress', (e) => {
        const data = JSON.parse(e.data);
        console.log('Finalization progress:', data);

        document.getElementById('finalization-message').textContent = data.message;
        document.getElementById('finalization-progress-bar').style.width = `${data.progress}%`;
    });

    finalizationEventSource.addEventListener('complete', (e) => {
        const data = JSON.parse(e.data);
        console.log('Finalization complete:', data);

        finalizationEventSource.close();
        finalizationEventSource = null;

        document.getElementById('finalization-progress-bar').style.width = '100%';
        showNotification('Finalization complete! All grades have been uploaded to Canvas. 🎉', () => {
            location.reload();
        });
    });

    finalizationEventSource.addEventListener('error', (e) => {
        console.error('Finalization SSE error:', e);

        if (finalizationEventSource && finalizationEventSource.readyState === EventSource.CLOSED) {
            console.log('SSE connection closed');
            finalizationEventSource = null;
        } else {
            document.getElementById('finalization-progress').style.backgroundColor = '#fee2e2';
            document.getElementById('finalization-message').textContent = 'Connection error during finalization';
        }
    });
}

document.getElementById('finalize-upload-dialog').addEventListener('click', (e) => {
    if (e.target.id === 'finalize-upload-dialog') {
        closeFinalizeUploadDialog();
    }
});
