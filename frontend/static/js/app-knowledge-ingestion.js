/**
 * @fileoverview Knowledge model controls, imports, PDF/TXT ingestion, embedding, and maintenance actions.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';


/**
 * Waits for a Knowledge backend worker after a transport failure or Stop request.
 *
 * @param {Object} operation - Registered operation handle.
 * @param {HTMLElement|null} statusElement - Element receiving lifecycle status.
 * @returns {Promise<Object>} Terminal backend operation snapshot.
 */
async function waitForKnowledgeModelOperation(operation, statusElement = null) {
  let consecutiveFailures = 0;
  let lastError = null;
  while (true) {
    try {
      const state = await window.operationCoordinator.status(operation);
      consecutiveFailures = 0;
      lastError = null;
      if (state.message && statusElement) statusElement.textContent = state.message;
      if (['completed', 'cancelled', 'failed'].includes(state.status)) return state;
    } catch (error) {
      consecutiveFailures += 1;
      lastError = error;
      if (consecutiveFailures >= 30) {
        const message = 'Cannot retrieve the backend operation status after 12 seconds. '
          + 'The request may still be running; do not start a duplicate registration. '
          + `Last status error: ${lastError?.message || 'connection unavailable'}`;
        if (statusElement) statusElement.textContent = message;
        throw new Error(message);
      }
    }
    await new Promise(resolve => window.setTimeout(resolve, 400));
  }
}

/**
 * Formats byte counters for visible SHA-256 progress.
 *
 * @param {number} value - Number of bytes.
 * @returns {string} Human-readable binary size.
 */
function formatKnowledgeBytes(value) {
  const bytes = Math.max(0, Number(value) || 0);
  if (bytes < 1024) return `${bytes.toLocaleString()} B`;
  const units = ['KiB', 'MiB', 'GiB', 'TiB'];
  let amount = bytes;
  let unitIndex = -1;
  do {
    amount /= 1024;
    unitIndex += 1;
  } while (amount >= 1024 && unitIndex < units.length - 1);
  return `${amount.toFixed(amount >= 100 ? 0 : 1)} ${units[unitIndex]}`;
}

/**
 * Starts a lightweight status poll while a model request is still in flight.
 *
 * @param {Object} operation - Registered operation handle.
 * @param {HTMLElement|null} statusElement - Visible status field.
 * @param {Function} isActive - Returns whether the request is still active.
 * @returns {Promise<void>} Resolves when polling is stopped or the operation is terminal.
 */
async function monitorKnowledgeModelOperation(operation, statusElement, isActive) {
  let consecutiveFailures = 0;
  let lastUpdateMarker = '';
  let lastBackendUpdateAt = Date.now();
  let lastIdleWarningMarker = '';
  let lastEventSequence = 0;
  let lastFallbackMessage = '';
  const startedAt = Date.now();
  const source = String(operation.kind || '').includes('.reranker.') ? 'RERANKER' : 'EMBEDDER';
  while (isActive()) {
    try {
      const state = await window.operationCoordinator.status(operation, {after_sequence: lastEventSequence});
      if (!isActive()) return;
      consecutiveFailures = 0;
      if (state.updated_at && state.updated_at !== lastUpdateMarker) {
        lastUpdateMarker = state.updated_at;
        lastBackendUpdateAt = Date.parse(state.updated_at) || Date.now();
        lastIdleWarningMarker = '';
      }

      // The backend retains operation events so rapid stages cannot disappear
      // between the frontend's 500 ms polling intervals.
      const backendEvents = Array.isArray(state.events) ? state.events : [];
      for (const event of backendEvents) {
        const sequence = Number(event.sequence || 0);
        if (sequence && sequence <= lastEventSequence) continue;
        const eventMessage = String(event.message || '').trim();
        if (eventMessage) {
          appendKnowledgeActivityLog(
            event.severity || 'info', source, eventMessage,
            {timestamp: event.timestamp, phase: event.phase, sequence}
          );
        }
        if (sequence) lastEventSequence = Math.max(lastEventSequence, sequence);
      }
      if (!backendEvents.length && state.message && state.message !== lastFallbackMessage) {
        lastFallbackMessage = state.message;
        appendKnowledgeActivityLog(
          state.status === 'failed' ? 'error' : 'info', source, state.message,
          {timestamp: state.updated_at, phase: state.phase}
        );
      }

      let message = state.message || 'Knowledge model operation is running…';
      const progress = state.progress || {};
      if (statusElement && progress.stage === 'sha256' && Number.isFinite(Number(progress.percent))) {
        message += ` · ${Number(progress.percent).toFixed(1)}% · ${formatKnowledgeBytes(progress.bytes_processed)} / `
          + `${formatKnowledgeBytes(progress.total_bytes)}`;
      } else if (statusElement && progress.stage === 'metadata'
          && Number.isFinite(Number(progress.metadata_fields_total))) {
        message += ` · ${Number(progress.metadata_fields_read || 0)} / `
          + `${Number(progress.metadata_fields_total || 0)} metadata fields`;
      }
      const idleSeconds = Math.max(0, Math.floor((Date.now() - lastBackendUpdateAt) / 1000));
      const elapsedSeconds = Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
      if (idleSeconds >= 15 && !['completed', 'cancelled', 'failed'].includes(state.status)) {
        if (progress.stage === 'native_constructor_start') {
          message += ` · Native model construction has reported no new checkpoint for ${idleSeconds}s `
            + `(operation running ${elapsedSeconds}s). llama.cpp does not expose constructor progress; `
            + 'check backend logs and GPU/CPU memory. Stop may wait until construction returns.';
        } else {
          message += ` · WARNING: backend progress has not changed for ${idleSeconds}s `
            + `(operation running ${elapsedSeconds}s). Check the backend log; do not submit a duplicate operation.`;
        }
        if (lastIdleWarningMarker !== lastUpdateMarker) {
          lastIdleWarningMarker = lastUpdateMarker;
          appendKnowledgeActivityLog(
            'warning', source,
            progress.stage === 'native_constructor_start'
              ? `No native constructor checkpoint for ${idleSeconds}s. llama.cpp does not expose internal constructor progress; inspect backend logs and GPU/CPU memory. Stop may wait for the constructor to return.`
              : `No backend progress update for ${idleSeconds}s. Operation is still active; do not submit a duplicate request.`,
            {phase: state.phase}
          );
        }
      }
      if (statusElement && message) statusElement.textContent = message;
      if (['completed', 'cancelled', 'failed'].includes(state.status)) {
        if (!backendEvents.length || !backendEvents.some(event => Number(event.sequence || 0) === lastEventSequence)) {
          appendKnowledgeActivityLog(
            state.status === 'failed' ? 'error' : (state.status === 'cancelled' ? 'warning' : 'info'),
            source, state.message || `Operation ${state.status}.`, {phase: state.phase}
          );
        }
        return;
      }
    } catch (error) {
      if (!isActive()) return;
      consecutiveFailures += 1;
      if (consecutiveFailures === 1) {
        appendKnowledgeActivityLog('warning', source, `Could not read backend operation status: ${error.message || error}`);
      } else if (consecutiveFailures === 5 && statusElement) {
        statusElement.textContent = 'Backend status is temporarily unavailable. The embedder operation may still be running; '
          + `do not retry yet. (${error.message || 'connection error'})`;
        appendKnowledgeActivityLog('warning', source, `Backend status unavailable for 2.5 seconds: ${error.message || 'connection error'}`);
      } else if (consecutiveFailures >= 20 && statusElement) {
        const detail = `Cannot read the backend operation state after 10 seconds. The request may still be running. `
          + `Last status error: ${error.message || 'connection unavailable'}`;
        statusElement.textContent = `ERROR: ${detail}`;
        if (consecutiveFailures === 20) appendKnowledgeActivityLog('error', source, detail);
      }
    }
    await new Promise(resolve => window.setTimeout(resolve, 500));
  }
}

/**
 * Recovers a queued ingestion job when the initial POST response is lost.
 *
 * The operation ID is bound to the durable job before it is put on the worker
 * queue, so this lookup does not submit the work a second time.
 *
 * @param {Object} operation - Registered ingestion operation.
 * @returns {Promise<{job?: Object, operationState?: Object}>} Job or terminal operation.
 */
async function recoverKnowledgeIngestionSubmission(operation) {
  const coordinator = window.operationCoordinator;
  while (true) {
    try {
      const job = await knowledgeApi(
        `/api/knowledge/jobs/by-operation/${encodeURIComponent(operation.id)}`
      );
      return {job};
    } catch (error) {
      if (error.status !== 404 && error.status < 500) throw error;
    }
    try {
      const state = await coordinator.status(operation);
      if (['completed', 'cancelled', 'failed'].includes(state.status)) {
        return {operationState: state};
      }
    } catch (_) {
      // A transport failure does not prove that the queued worker stopped.
    }
    await delay(400);
  }
}

/**
 * Waits for the ingestion worker—not the browser request—to reach a terminal state.
 *
 * @param {Object} operation - Registered ingestion operation.
 * @returns {Promise<Object>} Final operation snapshot.
 */
async function waitForKnowledgeIngestionOperation(operation) {
  const coordinator = window.operationCoordinator;
  while (true) {
    try {
      const state = await coordinator.status(operation);
      if (['completed', 'cancelled', 'failed'].includes(state.status)) return state;
    } catch (_) {
      // The durable job/worker remains authoritative during a transport outage.
    }
    await delay(300);
  }
}

/**
 * Runs one embedder/reranker lifecycle workflow with an operation-scoped Stop control.
 *
 * @param {string} operationKind - Backend operation kind.
 * @param {'embedder'|'reranker'} modelKind - Independent model lifecycle scope.
 * @param {HTMLElement|null} statusElement - Visible status field.
 * @param {Function} task - Async callback receiving request() and operation state.
 * @returns {Promise<any>} Task result, or null when cancelled.
 */
async function runKnowledgeModelOperation(operationKind, modelKind, statusElement, task) {
  const coordinator = window.operationCoordinator;
  if (!coordinator) {
    const error = new Error('Shared operation coordinator is unavailable.');
    appendKnowledgeActivityLog('error', modelKind.toUpperCase(), error.message);
    throw error;
  }
  const scope = `knowledge.${modelKind}`;
  const modelStopControl = document.getElementById(
    modelKind === 'embedder'
      ? 'stop-knowledge-embedder-operation'
      : 'stop-knowledge-reranker-operation'
  );
  const previous = coordinator.current(scope);
  if (previous) {
    appendKnowledgeActivityLog('warning', modelKind.toUpperCase(), 'A previous operation is still active; requesting its safe cancellation before starting another.');
    await coordinator.cancel(previous, {abortRequest: false});
    const previousState = await waitForKnowledgeModelOperation(previous, statusElement);
    if (!['completed', 'cancelled', 'failed'].includes(previousState.status)) {
      const error = new Error(`The previous ${modelKind} operation has not finished.`);
      appendKnowledgeActivityLog('error', modelKind.toUpperCase(), error.message);
      throw error;
    }
  }

  const operation = await coordinator.start(operationKind, {scope});
  appendKnowledgeActivityLog('info', modelKind.toUpperCase(), `Started ${operationKind} (${operation.id || 'operation ID pending'}).`);
  let outcome = 'completed';
  let failureMessage = '';
  let stopListener = null;
  let monitorActive = true;
  monitorKnowledgeModelOperation(
    operation, statusElement, () => monitorActive
  ).catch(error => {
    if (monitorActive && statusElement) {
      statusElement.textContent = `Backend status monitor failed: ${error.message || error}`;
      appendKnowledgeActivityLog('error', modelKind.toUpperCase(), `Backend status monitor failed: ${error.message || error}`);
    }
  });
  if (modelStopControl) {
    modelStopControl.hidden = false;
    modelStopControl.disabled = false;
    modelStopControl.textContent = 'STOP';
    stopListener = async () => {
      if (modelStopControl.disabled) return;
      modelStopControl.disabled = true;
      modelStopControl.textContent = 'STOPPING…';
      try {
        const state = await coordinator.cancel(operation, {abortRequest: false});
        appendKnowledgeActivityLog('warning', modelKind.toUpperCase(), state?.message || 'Stop requested; waiting for a safe cancellation point.');
        if (state?.cancellable === false) {
          modelStopControl.textContent = 'FINISHING…';
          if (statusElement) statusElement.textContent = state.message || 'Native cleanup has started; waiting for safe completion…';
        } else if (['cancelled', 'completed', 'failed'].includes(state?.status)) {
          modelStopControl.hidden = true;
        } else if (statusElement) {
          statusElement.textContent = state?.message || 'Stop requested; waiting for the worker to stop safely…';
        }
      } catch (error) {
        modelStopControl.disabled = false;
        modelStopControl.textContent = 'STOP';
        if (statusElement) statusElement.textContent = `Could not stop operation: ${error.message || error}`;
        appendKnowledgeActivityLog('error', modelKind.toUpperCase(), `Could not stop operation: ${error.message || error}`);
      }
    };
    modelStopControl.addEventListener('click', stopListener);
  }

  const request = async (url, options = {}) => {
    appendKnowledgeActivityLog('info', modelKind.toUpperCase(), `${String(options.method || 'GET').toUpperCase()} ${url}`);
    const {response} = await coordinator.request(operation, url, options);
    const payload = await readApiJson(response, `Knowledge request failed (${response.status}).`);
    appendKnowledgeActivityLog('info', modelKind.toUpperCase(), `Backend response received (${response.status}) for ${url}.`);
    return payload;
  };

  try {
    return await task({operation, request, isCurrent: () => coordinator.isCurrent(operation)});
  } catch (error) {
    appendKnowledgeActivityLog('error', modelKind.toUpperCase(), `${operationKind} request failed: ${error.message || error}`);
    let finalState = null;
    if (operation.dispatched) {
      finalState = await waitForKnowledgeModelOperation(operation, statusElement);
    } else {
      try { finalState = await coordinator.status(operation); } catch (_) { /* no worker was dispatched */ }
    }
    if (finalState?.status === 'cancelled' || operation.cancelRequested) {
      appendKnowledgeActivityLog('warning', modelKind.toUpperCase(), `${operationKind} was cancelled.`);
      return null;
    }
    if (finalState?.status === 'completed') {
      const responseError = new Error('The Knowledge operation completed, but its response was lost. Refresh the model status and retry if needed.');
      appendKnowledgeActivityLog('error', modelKind.toUpperCase(), responseError.message);
      throw responseError;
    }
    outcome = 'failed';
    failureMessage = finalState?.message || error?.message || String(error);
    if (finalState?.status === 'failed' && finalState.message) {
      appendKnowledgeActivityLog('error', modelKind.toUpperCase(), `Backend operation failed: ${finalState.message}`);
      throw new Error(finalState.message, {cause: error});
    }
    throw error;
  } finally {
    monitorActive = false;
    try { await coordinator.finish(operation, outcome, failureMessage); } catch (_) { /* backend worker may already have finalized it */ }
    if (modelStopControl && stopListener) {
      modelStopControl.removeEventListener('click', stopListener);
      modelStopControl.hidden = true;
      modelStopControl.disabled = false;
      modelStopControl.textContent = 'STOP';
    }
  }
}

/**
 * Updates knowledge mode buttons.
 *
 * @returns {void} No value.
 */
function updateKnowledgeModeButtons() {
  const visible = selectedKnowledgeEntries.filter(entry => !excludedKnowledgePaths.has(String(entry.path).toLowerCase()));
  // The per-file checkbox is the single source of truth for every queue action.
  // Unchecked rows remain visible but must not enable or enter an ingestion job.
  const checked = visible.filter(entry => entry.selected === true);
  const hasPdf = checked.some(entry => entry.type === 'PDF' && entry.valid !== false);
  const hasTxt = checked.some(entry => entry.type === 'TXT' || (entry.type === 'PDF' && entry.txt_exists));
  const hasProcessable = checked.some(entry => entry.type === 'TXT' || (entry.type === 'PDF' && entry.valid !== false));
  const runParseEmbed = document.getElementById('run-parse-embed');
  const runParse = document.getElementById('run-parse');
  const runEmbed = document.getElementById('run-embed');
  const removeSelected = document.getElementById('remove-knowledge-selected');
  const clearQueue = document.getElementById('clear-knowledge-queue');
  const refreshAll = document.getElementById('knowledge-refresh-all-documents');
  if (runParseEmbed) runParseEmbed.disabled = knowledgeJobRunning || !hasProcessable || !knowledgeEmbedderLoaded;
  if (runParse) runParse.disabled = knowledgeJobRunning || !hasPdf;
  if (runEmbed) runEmbed.disabled = knowledgeJobRunning || !hasTxt || !knowledgeEmbedderLoaded;
  if (refreshAll) refreshAll.disabled = knowledgeJobRunning || !ingestLibrarySelect?.value || !knowledgeEmbedderLoaded;
  const stopButton = document.getElementById('stop-knowledge-job');
  if (stopButton) {
    stopButton.hidden = !(knowledgeJobRunning && (activeKnowledgeJobId || activeKnowledgeIngestionOperation));
  }
  if (removeSelected) removeSelected.disabled = knowledgeJobRunning || !visible.some(entry => entry.selected);
  if (clearQueue) clearQueue.disabled = knowledgeJobRunning || !visible.length;
}

/**
 * Renders the selected PDF/TXT ingestion queue.
 *
 * @returns {*} Result of the operation.
 */
function renderKnowledgeQueue() {
  const visible = selectedKnowledgeEntries.filter(entry => !excludedKnowledgePaths.has(String(entry.path).toLowerCase()));
  const formatOptionalCount = value => value === null || value === undefined
    ? '—' : Number(value).toLocaleString();
  if (!visible.length) {
    knowledgeQueueBody.innerHTML = '<tr><td colspan="10" class="queue-empty">Drop PDF/TXT files here or use Add PDF/TXT files.</td></tr>';
  } else {
    knowledgeQueueBody.innerHTML = visible.map(entry => {
      const path = String(entry.path);
      const safePath = escapeHtml(path);
      const safeName = escapeHtml(entry.name || path.split(/[\\/]/).pop());
      const validation = entry.pdf_validator && typeof entry.pdf_validator === 'object'
        ? entry.pdf_validator : {};
      const pageValue = entry.pages ?? validation.page_count ?? entry.page_count;
      const wordValue = entry.word_count ?? validation.word_count;
      const pages = pageValue === null || pageValue === undefined
        ? '—' : Number(pageValue).toLocaleString();
      const status = escapeHtml(entry.status || 'Ready');
      const wordCount = wordValue === null || wordValue === undefined
        ? '—' : Number(wordValue).toLocaleString();
      const reasonText = String(entry.reason || validation.reason || '');
      const reason = escapeHtml(reasonText);
      const progress = escapeHtml(entry.progress || '—');
      // These counters describe successfully extracted media, not source
      // objects. They remain unknown until the parser has processed the PDF.
      const images = formatOptionalCount(entry.images_saved);
      const drawings = formatOptionalCount(entry.drawings_saved);
      const formulas = formatOptionalCount(entry.formulas_saved);
      const metadata = validation.metadata || entry.metadata || {};
      const validationRows = [
        ['File', validation.filename || entry.name || safeName],
        ['Path', validation.path || entry.path],
        ['Valid', validation.valid ?? entry.valid],
        ['Page count', validation.page_count ?? entry.page_count ?? entry.pages],
        ['Word count', validation.word_count ?? entry.word_count],
        ['Protected', validation.is_protected ?? entry.is_protected],
        ['Repaired', validation.is_repaired ?? entry.is_repaired],
        ['Reason', validation.reason || entry.reason || '—'],
        ...Object.entries(metadata).map(([key, value]) => [`Metadata · ${key}`, value]),
      ];
      const validationDetails = entry.type === 'PDF'
        ? `<details class="queue-validation-details"><summary>PDF details</summary><dl>${validationRows.map(([label, value]) =>
          `<dt>${escapeHtml(label)}</dt><dd>${escapeHtml(value === null || value === undefined ? '—' : (typeof value === 'object' ? JSON.stringify(value) : String(value)))}</dd>`
        ).join('')}</dl></details>` : '';
      const flags = [
        (validation.is_protected ?? entry.is_protected) ? 'Protected' : '',
        (validation.is_repaired ?? entry.is_repaired) ? 'Repaired' : '',
      ].filter(Boolean).map(escapeHtml).join(' · ');
      const statusTitle = [reasonText, flags].filter(Boolean).join(' · ');
      const invalid = (validation.valid ?? entry.valid) === false ? ' queue-invalid' : '';
      const selected = entry.selected ? ' checked' : '';
      return `<tr class="${invalid.trim()}" data-queue-path="${safePath}">` +
        `<td><input type="checkbox" data-queue-select="${safePath}"${selected} aria-label="Select ${safeName}"></td>` +
        `<td><div class="queue-name">${safeName}</div></td>` +
        `<td>${pages}</td><td>${progress}</td><td title="${escapeHtml(statusTitle)}">${status}${flags ? `<small class="queue-validation-flags">${flags}</small>` : ''}${validationDetails}</td>` +
        `<td class="queue-word-count">${wordCount}</td>` +
        `<td>${images}</td><td>${drawings}</td><td>${formulas}</td>` +
        `<td><button class="queue-remove" type="button" data-queue-remove="${safePath}" title="Remove from selection" aria-label="Remove ${safeName}">×</button></td></tr>`;
    }).join('');
  }
  const pdfs = visible.filter(entry => entry.type === 'PDF');
  const txts = visible.filter(entry => entry.type === 'TXT');
  const pages = pdfs.reduce((sum, entry) => sum + Number(entry.pages ?? entry.pdf_validator?.page_count ?? 0), 0);
  const knownWordCounts = pdfs
    .map(entry => entry.word_count ?? entry.pdf_validator?.word_count)
    .filter(value => value !== null && value !== undefined && Number.isFinite(Number(value)));
  const totalWords = knownWordCounts.reduce((sum, value) => sum + Number(value), 0);
  const wordSummary = knownWordCounts.length ? ` · ${totalWords.toLocaleString()} PDF words` : '';
  const checkedCount = visible.filter(entry => entry.selected === true).length;
  knowledgeQueueSummary.textContent = `${visible.length} files · ${checkedCount} checked · ${pdfs.length} PDFs · ${txts.length} TXT files · ${pages.toLocaleString()} PDF pages${wordSummary}`;
  updateKnowledgeModeButtons();
}

/**
 * Scans selected imported paths and updates the ingestion queue.
 *
 * @param {Array<*>} paths - Filesystem paths selected for ingestion.
 * @param {Object} [options] - Optional configuration values.
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function scanKnowledgePaths(paths, {selectNew = false} = {}) {
  const result = await knowledgeApi('/api/knowledge/scan', {
    method: 'POST', body: JSON.stringify({paths})
  });
  const existing = new Map(selectedKnowledgeEntries.map(entry => [String(entry.path).toLowerCase(), entry]));
  for (const rawEntry of result.entries || []) {
    const validation = rawEntry.pdf_validator && typeof rawEntry.pdf_validator === 'object'
      ? rawEntry.pdf_validator : null;
    const entry = validation ? {
      ...rawEntry,
      pages: rawEntry.pages ?? validation.page_count,
      page_count: rawEntry.page_count ?? validation.page_count,
      word_count: rawEntry.word_count ?? validation.word_count,
      valid: rawEntry.valid ?? validation.valid,
      reason: rawEntry.reason ?? validation.reason ?? '',
      is_protected: rawEntry.is_protected ?? validation.is_protected,
      is_repaired: rawEntry.is_repaired ?? validation.is_repaired,
      metadata: rawEntry.metadata ?? validation.metadata ?? {},
    } : rawEntry;
    const key = String(entry.path).toLowerCase();
    const prior = existing.get(key);
    const merged = {...prior, ...entry, selected: selectNew ? true : (prior?.selected ?? false)};
    if (entry.type === 'PDF' && entry.txt_fresh) {
      // A fresh TXT sibling means previous parser output still belongs to this
      // PDF. Keep its saved-media counts while refreshing PDFValidator fields.
      for (const field of ['images_saved', 'drawings_saved', 'formulas_saved']) {
        if (entry[field] === null || entry[field] === undefined) {
          merged[field] = prior?.[field] ?? null;
        }
      }
    }
    existing.set(key, merged);
    excludedKnowledgePaths.delete(key);
  }
  selectedKnowledgeEntries = [...existing.values()].sort((a, b) => String(a.path).localeCompare(String(b.path)));
  renderKnowledgeQueue();
  return result;
}

/**
 * Ask how to resolve duplicate source SHA-256 groups discovered by an import.
 * The same source document can still be placed in several topics separately;
 * this prompt only applies when physically importing bytes again.
 *
 * @param {Object} staged - Response from the staged import endpoint.
 * @returns {Promise<Object|null>} SHA-to-policy decisions, or null when cancelled.
 */
function promptKnowledgeImportDuplicates(staged) {
  const groups = Array.isArray(staged?.duplicates) ? staged.duplicates : [];
  if (!groups.length) return Promise.resolve({});

  let dialog = document.getElementById('knowledge-duplicate-import-dialog');
  if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.id = 'knowledge-duplicate-import-dialog';
    dialog.className = 'knowledge-duplicate-import-dialog';
    document.body.append(dialog);
  }
  const safe = value => escapeHtml(String(value ?? ''));
  dialog.innerHTML = `
    <form method="dialog" class="knowledge-duplicate-import-modal">
      <header class="knowledge-modal-header">
        <div>
          <div class="settings-eyebrow">SOURCE IDENTITY · SHA-256</div>
          <h2>Identical files found</h2>
          <p>Choose whether each repeated source should reuse/overwrite an existing import or become a separate physical copy.</p>
        </div>
        <button class="icon-button" type="button" data-duplicate-cancel aria-label="Cancel import">×</button>
      </header>
      <label class="knowledge-duplicate-global">
        Apply one choice to all duplicate groups
        <select id="knowledge-duplicate-global-choice">
          <option value="individual">Choose individually</option>
          <option value="overwrite">Overwrite / reuse all</option>
          <option value="copy">Create copies for all</option>
        </select>
      </label>
      <div class="knowledge-duplicate-groups">
        ${groups.map((group, index) => {
          const incoming = (group.incoming || []).map(item => item.name).join(', ');
          const existing = (group.existing || []).map(item => item.path || item.name).join('\n');
          const fileLabel = incoming || `Duplicate group ${index + 1}`;
          return `<section class="knowledge-duplicate-group">
            <div class="knowledge-duplicate-group-title">${safe(fileLabel)}</div>
            <div class="knowledge-duplicate-group-meta">SHA-256: <code>${safe(group.sha256)}</code></div>
            <div class="knowledge-duplicate-group-existing">${group.existing?.length
              ? `Already stored at: ${safe(existing)}`
              : 'Identical content appears more than once in this selection.'}</div>
            <label>Decision
              <select data-duplicate-sha="${safe(group.sha256)}">
                <option value="" selected disabled>Choose overwrite or create a copy</option>
                <option value="overwrite">Overwrite / reuse existing file (do not create another copy)</option>
                <option value="copy">Create a separate physical copy</option>
              </select>
            </label>
          </section>`;
        }).join('')}
      </div>
      <footer class="knowledge-duplicate-actions">
        <button type="button" class="secondary-button" data-duplicate-cancel>Cancel import</button>
        <button type="button" class="primary-button" data-duplicate-continue>Continue</button>
      </footer>
    </form>`;

  const globalChoice = dialog.querySelector('#knowledge-duplicate-global-choice');
  const continueButton = dialog.querySelector('[data-duplicate-continue]');
  const duplicateSelects = [...dialog.querySelectorAll('[data-duplicate-sha]')];
  const updateContinueState = () => {
    if (continueButton) continueButton.disabled = duplicateSelects.some(select => !select.value);
  };
  duplicateSelects.forEach(select => select.addEventListener('change', updateContinueState));
  updateContinueState();
  globalChoice?.addEventListener('change', () => {
    if (['overwrite', 'copy'].includes(globalChoice.value)) {
      duplicateSelects.forEach(select => { select.value = globalChoice.value; });
    } else {
      duplicateSelects.forEach(select => { select.value = ''; });
    }
    updateContinueState();
  });

  return new Promise(resolve => {
    let settled = false;
    const finish = value => {
      if (settled) return;
      settled = true;
      if (dialog.open) dialog.close();
      resolve(value);
    };
    dialog.querySelectorAll('[data-duplicate-cancel]').forEach(button => {
      button.addEventListener('click', () => finish(null), {once: true});
    });
    dialog.querySelector('[data-duplicate-continue]')?.addEventListener('click', () => {
      const choices = {};
      dialog.querySelectorAll('[data-duplicate-sha]').forEach(select => {
        choices[select.dataset.duplicateSha] = select.value;
      });
      finish(choices);
    }, {once: true});
    dialog.addEventListener('cancel', event => {
      event.preventDefault();
      finish(null);
    }, {once: true});
    dialog.addEventListener('close', () => finish(null), {once: true});
    dialog.showModal();
  });
}

/**
 * Resolves a staged import when duplicate SHA-256 values require a choice.
 *
 * @param {Object} staged - Import staging result.
 * @returns {Promise<Object>} Final committed import result.
 */
async function finalizeKnowledgeImport(staged) {
  if (!staged?.requires_duplicate_decision) return staged;
  appendKnowledgeActivityLog('warning', 'IMPORT',
    `${staged.duplicates?.length || 0} duplicate SHA-256 group(s) found; waiting for overwrite/copy choice.`);
  const choices = await promptKnowledgeImportDuplicates(staged);
  if (!choices) {
    await knowledgeApi('/api/knowledge/import/cancel', {
      method: 'POST', body: JSON.stringify({batch_id: staged.batch_id, choices: {}}),
    });
    appendKnowledgeActivityLog('warning', 'IMPORT', 'Import cancelled; staged source files were discarded.');
    return null;
  }
  const result = await knowledgeApi('/api/knowledge/import/resolve', {
    method: 'POST', body: JSON.stringify({batch_id: staged.batch_id, choices}),
  });
  appendKnowledgeActivityLog('info', 'IMPORT',
    `Duplicate decisions applied: ${result.uploaded || 0} physical copy/copies created; ${result.reused || 0} source reference(s) reused.`);
  return result;
}

const NATIVE_IMPORT_INBOX_RETRY_DELAYS_MS = [400, 800];
const NATIVE_IMPORT_INBOX_POLL_INTERVAL_MS = 2000;
const NATIVE_IMPORT_INBOX_BACKOFF_DELAYS_MS = [2000, 4000, 8000, 8000, 16000, 30000];
const NATIVE_IMPORT_INBOX_WARNING_AFTER_MS = 20000;
let nativeImportInboxPollTimer = null;
let nativeImportInboxPolling = false;
let nativeImportInboxPollingStarted = false;
let nativeImportInboxPollAgain = false;
let nativeImportInboxConsecutiveFailures = 0;
let nativeImportInboxFirstFailureAt = null;
let nativeImportInboxFailureActive = false;
let nativeImportInboxWakeHandlersBound = false;
const nativeImportInboxProcessing = new Set();
const nativeImportInboxRetryAfter = new Map();

/**
 * Handle one file-manager import by reusing the normal duplicate dialog and parser scan flow.
 *
 * @param {Object} item - Durable import notification from the backend inbox.
 * @returns {Promise<void>} Resolves after the item is imported, cancelled or reported.
 */
async function processNativeHelperImport(item) {
  const requestId = String(item?.request_id || '');
  if (!requestId || nativeImportInboxProcessing.has(requestId)) return;
  nativeImportInboxProcessing.add(requestId);
  try {
    appendKnowledgeActivityLog('info', 'FILE MANAGER',
      `Received ${Number(item.result?.total_files || item.result?.paths?.length || 0)} PDF/TXT file(s) from the native file-manager helper.`);

    const imported = await finalizeKnowledgeImport(item.result || {});
    if (!imported) {
      appendKnowledgeActivityLog('warning', 'FILE MANAGER', 'Import was cancelled; staged files were discarded.');
      await knowledgeApi('/api/knowledge/import/helper-ack', {
        method: 'POST', body: JSON.stringify({request_id: requestId}),
      });
      return;
    }

    const importPaths = Array.isArray(imported.paths) ? imported.paths : [];
    if (!importPaths.length) {
      throw new Error('The file-manager import completed without returning any mirrored PDF/TXT paths.');
    }
    selectedKnowledgePaths = [...new Set([...selectedKnowledgePaths, ...importPaths])];
    const scan = await scanKnowledgePaths(importPaths, {selectNew: true});
    knowledgeJobStatus.textContent = `File-manager import ready: ${importPaths.length} file(s) · `
      + `${scan.pdf_count || 0} PDFs · ${Number(scan.total_pages || 0).toLocaleString()} pages · ${scan.txt_count || 0} TXT files. `
      + 'Choose Parse or Parse + Embed to continue.';
    appendKnowledgeActivityLog('success', 'FILE MANAGER',
      `Mirrored and scanned ${importPaths.length} file(s); parser queue updated. ${scan.pdf_count || 0} PDF(s), ${scan.txt_count || 0} TXT file(s).`);
    await knowledgeApi('/api/knowledge/import/helper-ack', {
      method: 'POST', body: JSON.stringify({request_id: requestId}),
    });
  } catch (error) {
    const message = error.message || String(error);
    knowledgeJobStatus.textContent = `File-manager import could not be completed: ${message}`;
    appendKnowledgeActivityLog('error', 'FILE MANAGER', `Import ${requestId} failed: ${message}`);
    nativeImportInboxRetryAfter.set(requestId, Date.now() + 10000);
  } finally {
    nativeImportInboxProcessing.delete(requestId);
  }
}

/**
 * Fetches pending native file-manager imports, retrying brief transport failures.
 *
 * @returns {Promise<Object>} The pending-import response.
 * @throws {Error} If the inbox remains unavailable or returns an API error.
 */
async function fetchNativeImportInboxPending() {
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await knowledgeApi('/api/knowledge/import/helper-pending');
    } catch (error) {
      const message = String(error?.message || error || '');
      const isTransportFailure = error instanceof TypeError
        || error?.name === 'NetworkError'
        || /networkerror|failed to fetch/i.test(message);
      if (!isTransportFailure || attempt >= NATIVE_IMPORT_INBOX_RETRY_DELAYS_MS.length) {
        throw error;
      }
      await new Promise(resolve => window.setTimeout(
        resolve, NATIVE_IMPORT_INBOX_RETRY_DELAYS_MS[attempt]
      ));
    }
  }
}

/**
 * Polls the native file-manager inbox and processes at most one pending import.
 *
 * @returns {Promise<void>} Resolves after the current inbox poll.
 */
async function pollNativeImportInbox() {
  if (nativeImportInboxPolling) return null;
  nativeImportInboxPolling = true;
  try {
    const response = await fetchNativeImportInboxPending();
    // Any successful inbox response ends the outage and resets the
    // consecutive-failure timer. A later failure is a new incident.
    nativeImportInboxConsecutiveFailures = 0;
    nativeImportInboxFirstFailureAt = null;
    nativeImportInboxFailureActive = false;
    const pending = Array.isArray(response.imports) ? response.imports : [];
    for (const item of pending) {
      const requestId = String(item?.request_id || '');
      if (!requestId || nativeImportInboxProcessing.has(requestId)) continue;
      if ((nativeImportInboxRetryAfter.get(requestId) || 0) > Date.now()) continue;
      await processNativeHelperImport(item);
      // Process one request at a time because duplicate decisions use a modal.
      break;
    }
    return true;
  } catch (error) {
    nativeImportInboxConsecutiveFailures += 1;
    if (nativeImportInboxFirstFailureAt === null) {
      nativeImportInboxFirstFailureAt = Date.now();
    }
    const outageDuration = Date.now() - nativeImportInboxFirstFailureAt;
    if (!nativeImportInboxFailureActive && outageDuration >= NATIVE_IMPORT_INBOX_WARNING_AFTER_MS) {
      nativeImportInboxFailureActive = true;
      appendKnowledgeActivityLog('warning', 'FILE MANAGER',
        `File-manager import inbox has been unavailable for ${Math.round(outageDuration / 1000)} seconds: ${error.message || error}. Retrying automatically.`);
    }
    return false;
  } finally {
    nativeImportInboxPolling = false;
  }
}

/**
 * Schedules the next native file-import inbox poll.
 *
 * @param {number} delayMs - Delay before the next poll.
 */
function scheduleNativeImportInboxPoll(delayMs) {
  if (!nativeImportInboxPollingStarted) return;
  if (nativeImportInboxPollTimer !== null) {
    window.clearTimeout(nativeImportInboxPollTimer);
  }
  nativeImportInboxPollTimer = window.setTimeout(async () => {
    nativeImportInboxPollTimer = null;
    const succeeded = await pollNativeImportInbox();
    if (nativeImportInboxPollAgain) {
      nativeImportInboxPollAgain = false;
      scheduleNativeImportInboxPoll(0);
      return;
    }
    const nextDelay = succeeded
      ? NATIVE_IMPORT_INBOX_POLL_INTERVAL_MS
      : NATIVE_IMPORT_INBOX_BACKOFF_DELAYS_MS[
        Math.min(Math.max(0, nativeImportInboxConsecutiveFailures - 1),
          NATIVE_IMPORT_INBOX_BACKOFF_DELAYS_MS.length - 1)
      ];
    scheduleNativeImportInboxPoll(nextDelay);
  }, Math.max(0, Number(delayMs) || 0));
}

/** Wake the poller after browser connectivity or tab visibility returns. */
function wakeNativeImportInboxPolling() {
  if (!nativeImportInboxPollingStarted) return;
  if (document.visibilityState === 'hidden') return;
  if (nativeImportInboxPolling) {
    nativeImportInboxPollAgain = true;
    return;
  }
  scheduleNativeImportInboxPoll(0);
}

/** Starts the browser-side consumer for Explorer/Nautilus/Dolphin import requests. */
function startNativeImportInboxPolling() {
  if (nativeImportInboxPollingStarted) return;
  nativeImportInboxPollingStarted = true;
  if (!nativeImportInboxWakeHandlersBound) {
    window.addEventListener('online', wakeNativeImportInboxPolling);
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible') wakeNativeImportInboxPolling();
    });
    nativeImportInboxWakeHandlersBound = true;
  }
  // Read the durable inbox immediately once startup model restoration is
  // terminal. If the browser opens later, this runs immediately on that page.
  scheduleNativeImportInboxPoll(0);
}

/**
 * Collect files from a drag/drop payload while preserving dropped folder paths.
 *
 * Browsers deliberately hide absolute paths, but Chromium's FileSystemEntry API
 * exposes paths relative to a dropped folder. When unavailable, fall back to
 * File.webkitRelativePath or the individual filename.
 *
 * @param {DataTransfer|null|undefined} dataTransfer - Browser drag/drop payload.
 * @returns {Promise<Array<{file: File, relativePath: string}>>} Dropped files and safe relative paths.
 */
async function collectKnowledgeDropEntries(dataTransfer) {
  const items = Array.from(dataTransfer?.items || []);
  const entries = [];
  const readFile = entry => new Promise((resolve, reject) => {
    entry.file(resolve, reject);
  });
  const readDirectoryBatch = reader => new Promise((resolve, reject) => {
    reader.readEntries(resolve, reject);
  });

  async function walkEntry(entry, parentPath = '') {
    if (entry.isFile) {
      const file = await readFile(entry);
      entries.push({
        file,
        relativePath: [parentPath, entry.name].filter(Boolean).join('/'),
      });
      return;
    }
    if (!entry.isDirectory) return;
    const reader = entry.createReader();
    const directoryPath = [parentPath, entry.name].filter(Boolean).join('/');
    while (true) {
      const children = await readDirectoryBatch(reader);
      if (!children.length) break;
      for (const child of children) await walkEntry(child, directoryPath);
    }
  }

  if (items.some(item => typeof item.webkitGetAsEntry === 'function')) {
    for (const item of items) {
      const entry = item.webkitGetAsEntry?.();
      if (entry) {
        await walkEntry(entry);
      } else if (item.kind === 'file') {
        const file = item.getAsFile?.();
        if (file) entries.push({file, relativePath: file.webkitRelativePath || file.name});
      }
    }
  }
  if (entries.length) return entries;
  return Array.from(dataTransfer?.files || []).map(file => ({
    file,
    relativePath: file.webkitRelativePath || file.name,
  }));
}

/**
 * Uploads dropped PDF/TXT files into the local Knowledge imports area.
 *
 * @param {FileList|File[]|Array<{file: File, relativePath: string}>} fileList - Dropped file entries.
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function uploadDroppedKnowledgeFiles(fileList) {
  const dropped = Array.from(fileList || []).map(item => {
    if (item && item.file) return item;
    return {file: item, relativePath: item?.webkitRelativePath || item?.name || ''};
  });
  const accepted = dropped.filter(item => /\.(pdf|txt)$/i.test(item.file?.name || ''));
  const rejected = dropped.length - accepted.length;
  if (!accepted.length) {
    knowledgeJobStatus.textContent = 'No supported files found. Drop PDF or TXT files.';
    return;
  }

  const formData = new FormData();
  for (const item of accepted) {
    const file = item.file;
    formData.append('files', file, file.name);
    formData.append('relative_paths', item.relativePath || file.webkitRelativePath || file.name);
  }
  knowledgeJobStatus.textContent = `Hashing and staging ${accepted.length} dropped PDF/TXT file(s)…`;
  const response = await fetch('/api/knowledge/upload', {
    method: 'POST',
    body: formData,
    cache: 'no-store',
  });
  const staged = await readApiJson(response, 'Could not upload dropped files.');
  const uploaded = await finalizeKnowledgeImport(staged);
  if (!uploaded) {
    knowledgeJobStatus.textContent = 'Import cancelled. No library references were changed.';
    return;
  }
  const paths = Array.isArray(uploaded.paths) ? uploaded.paths : [];
  if (!paths.length) throw new Error('The upload completed without returning any local file paths.');

  selectedKnowledgePaths = [...new Set([...selectedKnowledgePaths, ...paths])];
  knowledgeJobStatus.textContent = `Scanning ${paths.length} dropped file(s) and counting PDF pages…`;
  const scan = await scanKnowledgePaths(paths, {selectNew: true});
  const notes = [
    `${uploaded.uploaded || 0} uploaded`,
    uploaded.reused ? `${uploaded.reused} already imported` : '',
    `${scan.pdf_count} PDFs`,
    `${scan.txt_count} TXT files`,
    `${Number(scan.total_pages || 0).toLocaleString()} pages`,
    scan.invalid_pdf_count ? `${scan.invalid_pdf_count} invalid PDF(s)` : '',
    rejected ? `${rejected} unsupported file(s) skipped` : '',
  ].filter(Boolean);
  knowledgeJobStatus.textContent = `Drop complete: ${notes.join(' · ')}`;
}

/**
 * Sets the current Knowledge GGUF path and records whether it is a deliberate user choice.
 *
 * @param {'embedder'|'reranker'} kind - Knowledge model type.
 * @param {string} path - Full or project-relative GGUF path.
 * @param {'manual'|'profile'|'backend'} source - Origin of the value.
 * @returns {void}
 */
function setKnowledgeModelPath(kind, path, source = 'backend') {
  const input = kind === 'embedder' ? knowledgeEmbedderPath : knowledgeRerankerPath;
  if (!input) return;
  input.value = String(path || '');
  input.dataset.pathSource = source;
}

/**
 * Returns whether a path field contains a user choice that status refreshes must preserve.
 *
 * @param {'embedder'|'reranker'} kind - Knowledge model type.
 * @returns {boolean}
 */
function isKnowledgeModelPathManual(kind) {
  const input = kind === 'embedder' ? knowledgeEmbedderPath : knowledgeRerankerPath;
  return input?.dataset.pathSource === 'manual';
}

knowledgeEmbedderPath?.addEventListener('input', () => {
  knowledgeEmbedderPath.dataset.pathSource = 'manual';
});
knowledgeRerankerPath?.addEventListener('input', () => {
  knowledgeRerankerPath.dataset.pathSource = 'manual';
});

/**
 * Opens the file or folder picker for Knowledge ingestion.
 *
 * @param {string} kind - Type of item or operation, such as chat, folder, embedder, or reranker.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function browseKnowledge(kind) {
  if (kind === 'embedder' || kind === 'reranker') {
    appendKnowledgeActivityLog('info', kind.toUpperCase(), 'Opening model file picker.');
  }
  const result = await knowledgeApi(`/api/knowledge/browse?kind=${encodeURIComponent(kind)}`, {method: 'POST', body: '{}'});
  if (kind === 'embedder' || kind === 'reranker') {
    if (result.cancelled) {
      appendKnowledgeActivityLog('info', kind.toUpperCase(), 'Model selection cancelled.');
      return;
    }
    const modelPath = String(result.model_path || result.selection || '').trim();
    if (!modelPath) throw new Error('The file picker did not return a GGUF path.');
    setKnowledgeModelPath(kind, modelPath, 'manual');
    const status = kind === 'embedder' ? knowledgeEmbedderStatus : knowledgeRerankerStatus;
    if (status) status.textContent = `Selected: ${modelPath}`;
    appendKnowledgeActivityLog('info', kind.toUpperCase(), `Selected GGUF: ${modelPath.split(/[\\/]/).pop() || modelPath}`);
  } else if (Array.isArray(result.selection) && result.selection.length) {
    knowledgeJobStatus.textContent = 'Mirroring selected PDF/TXT files and calculating SHA-256…';
    try {
      const staged = await knowledgeApi('/api/knowledge/import', {
        method: 'POST', body: JSON.stringify({paths: result.selection})
      });
      const imported = await finalizeKnowledgeImport(staged);
      if (!imported) {
        knowledgeJobStatus.textContent = 'Import cancelled. No library references were changed.';
        return;
      }
      const importPaths = Array.isArray(imported.paths) ? imported.paths : [];
      if (!importPaths.length) throw new Error('No PDF/TXT files were copied into the imports folder.');
      selectedKnowledgePaths = [...new Set([...selectedKnowledgePaths, ...importPaths])];
      knowledgeJobStatus.textContent = `Scanning ${importPaths.length} imported file(s) and counting PDF pages…`;
      const scan = await scanKnowledgePaths(importPaths, {selectNew: true});
      knowledgeJobStatus.textContent = `Import complete: ${imported.uploaded || 0} copied · ${imported.reused || 0} already imported · ` +
        `${scan.pdf_count} PDFs · ${scan.total_pages.toLocaleString()} pages · ${scan.txt_count} TXT files` +
        (scan.invalid_pdf_count ? ` · ${scan.invalid_pdf_count} invalid PDF(s)` : '');
    } catch (error) {
      knowledgeJobStatus.textContent = error.message || String(error);
    }
  }
}

/**
 * Loads the selected embedding or reranker model on the requested device.
 *
 * @param {string} kind - Type of item or operation, such as chat, folder, embedder, or reranker.
 * @param {string} [placement] - Requested model device placement.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function loadKnowledgeModel(kind, placement = 'gpu') {
  if (kind === 'embedder' && typeof registerAndActivateKnowledgeEmbedder === 'function') {
    try {
      await registerAndActivateKnowledgeEmbedder(placement);
    } catch (error) {
      const failure = error.message || String(error);
      try {
        await refreshKnowledgeStatus();
        const latest = window.latestKnowledgeStatus || {};
        const residency = latest.embedder_loaded
          ? `Previous instance remains loaded: ${latest.embedder_name || 'embedder'} on ${latest.embedder_device || 'unknown device'}.`
          : 'No embedder instance is loaded.';
        knowledgeEmbedderStatus.textContent = `EMBEDDER LOAD FAILED: ${failure} ${residency}`;
      } catch (refreshError) {
        knowledgeEmbedderStatus.textContent = `EMBEDDER LOAD FAILED: ${failure} `
          + `Backend status refresh also failed: ${refreshError.message || refreshError}`;
      }
    }
    return;
  }
  const path = String(knowledgeRerankerPath?.value || '').trim();
  const gpuLayers = placement === 'cpu' ? 0 : -1;
  const device = placement === 'cpu' ? 'CPU' : 'GPU';
  if (!path) { knowledgeRerankerStatus.textContent = 'Select a GGUF model first.'; return; }
  knowledgeRerankerStatus.textContent = `Loading on ${device}…`;
  try {
    const result = await runKnowledgeModelOperation(
      'knowledge.reranker.load', 'reranker', knowledgeRerankerStatus,
      ({request}) => request('/api/knowledge/models/reranker/load', {
        method: 'POST', body: JSON.stringify({model_path: path, n_gpu_layers: gpuLayers})
      })
    );
    if (!result) {
      await refreshKnowledgeStatus();
      const latest = window.latestKnowledgeStatus || {};
      const residency = latest.reranker_loaded
        ? `Reranker remains loaded: ${latest.reranker_name || 'model'} (${latest.reranker_device || 'device unknown'}).`
        : 'No reranker instance is currently loaded.';
      knowledgeRerankerStatus.textContent = `Reranker load stopped. ${residency}`;
      updateKnowledgeModeButtons();
      return;
    }
    knowledgeRerankerStatus.textContent = result.already_loaded
      ? `Already loaded: ${result.model_name} · ${result.device || device}`
      : `Loaded: ${result.model_name} · ${result.device || device}`;
    setKnowledgeModelPath('reranker', result.model_path, 'backend');
  } catch (error) {
    const failureMessage = error.message || String(error);
    try {
      const latest = await knowledgeApi('/api/knowledge/status');
      await refreshKnowledgeStatus();
      knowledgeRerankerStatus.textContent = latest.reranker_loaded
        ? `Load failed: ${failureMessage} · Current instance remains loaded on ${latest.reranker_device || 'its previous device'} (${latest.reranker_name || 'model'})`
        : `Load failed: ${failureMessage}`;
      updateKnowledgeModeButtons();
    } catch (_) {
      knowledgeRerankerStatus.textContent = `Load failed: ${failureMessage}`;
    }
  }
}


/**
 * Runs Knowledge metadata and vector garbage collection.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function runKnowledgeGarbageCollection() {
  const status = document.getElementById('knowledge-maintenance-status');
  status.textContent = 'Checking for orphaned metadata and conversation files…';
  const preview = await knowledgeApi('/api/knowledge/garbage-collect', {
    method: 'POST', body: JSON.stringify({confirm: false})
  });
  const summary = `${preview.orphaned_documents || 0} orphaned documents, `
    + `${preview.orphaned_vector_documents || 0} orphaned vector document groups, `
    + `${preview.orphaned_chats || 0} orphaned chat records, `
    + `${preview.orphan_conversation_file_count || 0} orphaned conversation files`;
  if (!preview.orphaned_documents && !preview.orphaned_vector_documents
      && !preview.orphaned_chats && !preview.orphan_conversation_file_count) {
    status.textContent = 'No orphaned records found.';
    return;
  }
  if (!window.confirm(`Garbage collection found ${summary}. Remove these records and their unreachable vectors? Original PDF/TXT files will not be deleted.`)) {
    status.textContent = `Preview only: ${summary}. No changes made.`;
    return;
  }
  const result = await knowledgeApi('/api/knowledge/garbage-collect', {
    method: 'POST', body: JSON.stringify({confirm: true})
  });
  const cleanupErrors = Array.isArray(result.vector_cleanup_errors)
    ? result.vector_cleanup_errors : [];
  const cleanupWarning = result.vector_cleanup_error
    || (cleanupErrors.length ? cleanupErrors.join('; ') : '');
  status.textContent = `${cleanupWarning ? 'WARNING: Vector cleanup is incomplete. ' : ''}`
    + `Removed ${result.orphaned_documents || 0} orphaned documents, `
    + `${result.orphaned_chats || 0} chat records, `
    + `${result.orphan_conversation_file_count || 0} conversation files; `
    + `${result.vectors_deleted || 0} vector document groups. Original files kept.`
    + (cleanupWarning ? ` Cleanup details: ${cleanupWarning}` : '');
  await refreshKnowledgeStatus();
  await loadKnowledgeManagerTree(knowledgeManagerLibraryId);
  if (knowledgeChatState?.library_id === knowledgeManagerLibraryId) {
    await loadKnowledgeTree(knowledgeManagerLibraryId);
  }
}

/**
 * Runs LanceDB vector maintenance without re-embedding documents.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function runKnowledgeVectorMaintenance() {
  const status = document.getElementById('knowledge-maintenance-status');
  status.textContent = 'Optimizing LanceDB and checking its ANN index…';
  const result = await knowledgeApi('/api/knowledge/maintenance', {
    method: 'POST',
    body: JSON.stringify({cleanup_older_than_days: 7})
  });
  const index = result.ann_index || {};
  const indexText = index.status === 'created' || index.status === 'rebuilt'
    ? `${index.status} ${index.index_type} (${index.row_count} vectors)`
    : (index.status === 'failed' ? `ANN index failed: ${index.error}`
      : (index.status === 'index_state_unknown'
        ? `ANN index unchanged (${index.row_count ?? result.row_count ?? 0} vectors)`
        : `${index.status || 'ANN index unchanged'} (${index.row_count ?? result.row_count ?? 0} vectors)`));
  const pendingCleanup = Number(result.pending_index_cleanup?.pending || 0);
  status.textContent = `${pendingCleanup > 0 ? `Pending cleanup records: ${pendingCleanup}. ` : ''}`
    + `LanceDB compaction: ${result.compaction || 'not run'} · `
    + `old versions: ${result.old_versions || 'not cleaned'} · ${indexText}`;
  await refreshKnowledgeStatus();
}

/**
 * Renames the currently selected Knowledge library.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function renameKnowledgeLibrary() {
  const library = knowledgeLibraries.find(item => item.id === knowledgeManagerLibrarySelect.value);
  if (!library) return;
  const name = await promptName('Rename knowledge library', 'Library name', library.name);
  if (name === null) return;
  await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(library.id)}`, {
    method: 'PATCH', body: JSON.stringify({name})
  });
  await refreshKnowledgeStatus();
  await loadKnowledgeManagerTree(library.id);
}

/**
 * Deletes the selected Knowledge library after confirmation.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function deleteKnowledgeLibrary() {
  const library = knowledgeLibraries.find(item => item.id === knowledgeManagerLibrarySelect.value);
  if (!library || library.id === 'default') {
    knowledgeJobStatus.textContent = 'The default library cannot be deleted.';
    return;
  }
  if (!window.confirm(`Delete library "${library.name}" and its references? Documents still used by another library remain indexed. Unreferenced metadata and vectors are removed; original PDF/TXT files are kept.`)) return;
  const deletedActiveLibrary = knowledgeChatState?.library_id === library.id;
  const result = await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(library.id)}`, {method: 'DELETE'});
  const cleanupErrors = Array.isArray(result.vector_cleanup_errors)
    ? result.vector_cleanup_errors : [];
  const cleanupWarning = result.vector_cleanup_error
    || (cleanupErrors.length ? cleanupErrors.join('; ') : '');
  knowledgeManagerTopicId = '';
  await refreshKnowledgeStatus();
  if (deletedActiveLibrary) {
    await loadKnowledgeChatState();
    await saveKnowledgeChatSettings();
  }
  const fallbackLibraryId = knowledgeLibraries.some(item => item.id === knowledgeManagerLibraryId)
    ? knowledgeManagerLibraryId : (knowledgeLibraries[0]?.id || 'default');
  knowledgeManagerLibraryId = fallbackLibraryId;
  if (knowledgeManagerLibrarySelect) knowledgeManagerLibrarySelect.value = fallbackLibraryId;
  await loadKnowledgeManagerTree(fallbackLibraryId);
  knowledgeJobStatus.textContent = cleanupWarning
    ? `WARNING: Library deleted, but vector cleanup failed; stale vector rows may remain: ${cleanupWarning}`
    : `Library "${library.name}" deleted.`;
}

/**
 * Clears document references from the selected Knowledge library.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function clearKnowledgeLibrary() {
  const library = knowledgeLibraries.find(item => item.id === knowledgeManagerLibrarySelect.value);
  if (!library) return;
  const message = `Clear library "${library.name}"? This removes all topics, document references, unused embedding profiles and vectors from this library. The library itself and all original PDF/TXT files are kept. Documents shared with other libraries remain available there.`;
  if (!window.confirm(message)) return;
  knowledgeJobStatus.textContent = `Clearing "${library.name}"…`;
  const result = await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(library.id)}/clear`, {
    method: 'POST', body: '{}',
  });
  knowledgeManagerTopicId = '';
  if (knowledgeChatState?.library_id === library.id) {
    await loadKnowledgeChatState();
  }
  await refreshKnowledgeStatus();
  knowledgeManagerLibraryId = library.id;
  knowledgeManagerLibrarySelect.value = library.id;
  await loadKnowledgeManagerTree(library.id);
  const cleanupErrors = Array.isArray(result.vector_cleanup_errors)
    ? result.vector_cleanup_errors : [];
  const cleanupWarning = result.vector_cleanup_error
    || (cleanupErrors.length ? cleanupErrors.join('; ') : '');
  knowledgeJobStatus.textContent = `${cleanupWarning ? 'WARNING: Vector cleanup failed; stale vector rows may remain. ' : ''}`
    + `Library cleared: ${result.deleted_topics || 0} topics, `
    + `${result.deleted_documents || 0} unshared documents, `
    + `${result.vectors_deleted || 0} vector document groups removed. Original files kept.`
    + (cleanupWarning ? ` Cleanup details: ${cleanupWarning}` : '');
}

/**
 * Creates knowledge topic.
 *
 * @param {string} [parentTopicId] - Parent topic identifier, or null when creating a root topic.
 * @param {string} [libraryId] - Identifier of the Knowledge library.
 * @param {string} [view] - Knowledge tree view to update.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function createKnowledgeTopic(parentTopicId = null, libraryId = knowledgeChatState?.library_id, view = 'chat') {
  if (!libraryId) throw new Error('Select a library first.');
  const name = await promptName(parentTopicId ? 'New subtopic' : 'New topic', 'Topic name');
  if (name === null) return;
  const result = await knowledgeApi('/api/knowledge/topics', {
    method: 'POST', body: JSON.stringify({library_id: libraryId, name, parent_topic_id: parentTopicId})
  });
  await refreshKnowledgeStatus();
  if (view === 'manager') {
    // Keep the selected parent as the target. When no parent was selected,
    // the selector stays at library root so consecutive topics are siblings.
    knowledgeManagerTopicId = parentTopicId || '';
    await loadKnowledgeManagerTree(libraryId);
    if (knowledgeChatState?.library_id === libraryId) await loadKnowledgeTree(libraryId);
  } else {
    await loadKnowledgeTree(libraryId);
  }
}

/**
 * Renames the currently selected Knowledge topic.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function renameSelectedKnowledgeTopic() {
  const topicId = knowledgeManagerTopicId;
  if (!topicId || !knowledgeManagerTree) return;
  const topic = flattenKnowledgeTopics(knowledgeManagerTree.topics || []).find(item => item.id === topicId);
  if (!topic) return;
  const name = await promptName('Rename topic', 'Topic name', topic.name);
  if (name === null) return;
  await knowledgeApi(`/api/knowledge/topics/${encodeURIComponent(topicId)}`, {
    method: 'PATCH', body: JSON.stringify({name})
  });
  await refreshKnowledgeStatus();
  await loadKnowledgeManagerTree(knowledgeManagerLibraryId);
  if (knowledgeChatState?.library_id === knowledgeManagerLibraryId) {
    await loadKnowledgeTree(knowledgeManagerLibraryId);
  }
}

/**
 * Deletes the selected Knowledge topic after confirmation.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function deleteSelectedKnowledgeTopic() {
  const topicId = String(knowledgeManagerTopicId || '');
  const libraryId = knowledgeManagerLibraryId;
  if (!topicId || !libraryId) return;
  // The manager tree may be stale after another view/session deleted a topic.
  await loadKnowledgeManagerTree(libraryId);
  const topic = flattenKnowledgeTopics(knowledgeManagerTree.topics || []).find(item => item.id === topicId);
  if (!topic) {
    knowledgeJobStatus.textContent = 'The selected topic no longer exists. Library Management has been refreshed.';
    return;
  }
  if (!window.confirm(`Delete topic "${topic.name}"? Documents still referenced elsewhere remain indexed. Documents with no remaining library/topic placement are removed from metadata and vectors; original PDF/TXT files are kept.`)) return;
  let result;
  try {
    result = await knowledgeApi(
      `/api/knowledge/topics/${encodeURIComponent(topicId)}`, {method: 'DELETE'}
    );
  } catch (error) {
    await loadKnowledgeManagerTree(libraryId).catch(() => {});
    await refreshKnowledgeStatus().catch(() => {});
    if (/no longer exist|not found/i.test(error.message || String(error))) {
      knowledgeJobStatus.textContent = 'The topic was already deleted elsewhere. Library Management has been refreshed.';
      return;
    }
    throw error;
  }
  const deletedTopicIdSet = new Set(result.deleted_topic_ids || flattenKnowledgeTopics([topic]).map(item => item.id));
  await refreshKnowledgeAfterTopicDeletion(libraryId, deletedTopicIdSet, 'manager');
  const cleanupErrors = Array.isArray(result.vector_cleanup_errors)
    ? result.vector_cleanup_errors : [];
  const cleanupWarning = result.vector_cleanup_error
    || (cleanupErrors.length ? cleanupErrors.join('; ') : '');
  if (cleanupWarning) {
    knowledgeJobStatus.textContent = `WARNING: Topic deleted, but vector cleanup failed; stale vector rows may remain: ${cleanupWarning}`;
  }
}

/**
 * Deletes the selected Knowledge topics as a batch.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function deleteSelectedKnowledgeTopics() {
  if (!knowledgeManagerLibraryId) return;
  // Compute checked roots from the latest backend tree so stale topic IDs are
  // never submitted to the batch delete endpoint.
  await loadKnowledgeManagerTree(knowledgeManagerLibraryId);
  const {rootIds, topicIds} = getCheckedKnowledgeTopicSelection();
  if (!rootIds.length || !topicIds.length || !knowledgeManagerTree) {
    knowledgeJobStatus.textContent = 'Library Management was refreshed. There are no existing selected topics to delete.';
    return;
  }

  const allTopics = flattenKnowledgeTopics(knowledgeManagerTree.topics || []);
  const selectedTopics = topicIds
    .map(id => allTopics.find(topic => topic.id === id))
    .filter(Boolean);
  const detail = topicIds.length === 1
    ? `1 topic (${selectedTopics[0]?.name || 'selected topic'})`
    : `${topicIds.length} topics`;
  if (!window.confirm(
    `Delete ${detail}, including all selected topic descendants? Documents still referenced elsewhere remain indexed. Documents with no remaining library/topic placement are removed from metadata and vectors; original PDF/TXT files are kept. This cannot be undone.`
  )) return;

  let result;
  try {
    result = await knowledgeApi('/api/knowledge/topics', {
      method: 'DELETE',
      body: JSON.stringify({library_id: knowledgeManagerLibraryId, topic_ids: rootIds}),
    });
  } catch (error) {
    await loadKnowledgeManagerTree(knowledgeManagerLibraryId).catch(() => {});
    await refreshKnowledgeStatus().catch(() => {});
    if (/no longer exist|not found/i.test(error.message || String(error))) {
      knowledgeJobStatus.textContent = 'One or more topics were already deleted elsewhere. Library Management has been refreshed; review the remaining selection.';
      return;
    }
    throw error;
  }
  const deletedTopicIdSet = new Set(result.deleted_topic_ids || topicIds);
  await refreshKnowledgeAfterTopicDeletion(knowledgeManagerLibraryId, deletedTopicIdSet, 'manager');
  const cleanupErrors = Array.isArray(result.vector_cleanup_errors)
    ? result.vector_cleanup_errors : [];
  const cleanupWarning = result.vector_cleanup_error
    || (cleanupErrors.length ? cleanupErrors.join('; ') : '');
  knowledgeJobStatus.textContent = cleanupWarning
    ? `WARNING: Topics deleted, but vector cleanup failed; stale vector rows may remain: ${cleanupWarning}`
    : `Deleted ${result.deleted_topics || deletedTopicIdSet.size} topics.`;
}

/**
 * Transfers knowledge item.
 *
 * @param {string} kind - Type of item or operation, such as chat, folder, embedder, or reranker.
 * @param {string} itemId - Identifier of the document or topic being moved.
 * @param {string} sourceTopicId - Current topic identifier for the moved item.
 * @param {boolean} copyItem - Whether the library item should be copied instead of moved.
 * @param {string} [libraryId] - Identifier of the Knowledge library.
 * @param {string} [view] - Knowledge tree view to update.
 * @param {string} [placement] - Requested model device placement.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function transferKnowledgeItem(
  kind, itemId, sourceTopicId, copyItem, libraryId = knowledgeChatState?.library_id,
  view = 'chat', placement = {}
) {
  if (!libraryId) throw new Error('Select a library first.');
  if (kind === 'topic') {
    await knowledgeApi('/api/knowledge/topics/transfer', {
      method: 'POST', body: JSON.stringify({
        item_id: itemId,
        target_parent_id: placement.targetParentId ?? null,
        insert_before_topic_id: placement.insertBeforeTopicId ?? null,
        copy_item: copyItem
      })
    });
  } else {
    await knowledgeApi('/api/knowledge/documents/transfer', {
      method: 'POST', body: JSON.stringify({
        document_id: itemId, library_id: libraryId,
        source_topic_id: sourceTopicId || null,
        target_topic_id: placement.targetTopicId ?? null,
        insert_before_document_id: placement.insertBeforeDocumentId ?? null,
        copy_item: copyItem
      })
    });
  }
  await refreshKnowledgeStatus();
  if (view === 'manager') {
    await loadKnowledgeManagerTree(libraryId);
    if (knowledgeChatState?.library_id === libraryId) await loadKnowledgeTree(libraryId);
  } else {
    await loadKnowledgeTree(libraryId);
  }
}

/**
 * Collects the current PDF parser options from the settings panel.
 *
 * @returns {Object} Result of the operation.
 */
function getPdfParserSettings() {
  const checked = id => Boolean(document.getElementById(id)?.checked);
  const number = (id, fallback, min, max) => {
    const parsed = Number.parseInt(document.getElementById(id)?.value ?? String(fallback), 10);
    return Number.isFinite(parsed) ? Math.max(min, Math.min(max, parsed)) : fallback;
  };
  return {
    save_images: checked('pdf-save-images'),
    save_drawings: checked('pdf-save-drawings'),
    save_formulas: checked('pdf-save-formulas'),
    detect_tables_with_lines: checked('pdf-tables-lines'),
    detect_tables_without_lines: checked('pdf-tables-no-lines'),
    enable_margin_check: checked('pdf-margin-check'),
    hyphen_fix_enabled: checked('pdf-hyphen-fix'),
    include_metadata: checked('pdf-include-metadata'),
    preserve_layout: checked('pdf-preserve-layout'),
    min_size_px: number('pdf-min-size', 100, 10, 5000),
    max_items_per_page: number('pdf-max-items', 10, 1, 100),
    cores: number('pdf-parser-cores', 0, 0, 64)
  };
}

/**
 * Collects the current document chunk size and overlap settings.
 *
 * @returns {Object} Result of the operation.
 * @throws {Error} If the operation cannot complete.
 */
const MAX_KNOWLEDGE_CHUNK_SIZE = 5000;
const knowledgeChunkSizeInput = document.getElementById('knowledge-chunk-size');
const knowledgeChunkOverlapInput = document.getElementById('knowledge-chunk-overlap');

/** Keeps the editable chunk controls within the backend's accepted character limits. */
/**
 * Clamps snippet size and overlap inputs to the application limits.
 *
 * @returns {void} No value.
 */
function enforceKnowledgeChunkInputLimits() {
  if (!knowledgeChunkSizeInput || !knowledgeChunkOverlapInput) return;

  const parseInput = (input, fallback) => {
    const value = Number.parseInt(input.value, 10);
    return Number.isFinite(value) ? value : fallback;
  };
  const chunkSize = Math.max(1, Math.min(
    MAX_KNOWLEDGE_CHUNK_SIZE, parseInput(knowledgeChunkSizeInput, 2000)
  ));
  knowledgeChunkSizeInput.max = String(MAX_KNOWLEDGE_CHUNK_SIZE);
  if (knowledgeChunkSizeInput.value.trim() && parseInput(knowledgeChunkSizeInput, chunkSize) !== chunkSize) {
    knowledgeChunkSizeInput.value = String(chunkSize);
  }

  const maxOverlap = Math.max(0, Math.min(MAX_KNOWLEDGE_CHUNK_SIZE - 1, chunkSize - 1));
  knowledgeChunkOverlapInput.max = String(maxOverlap);
  const overlap = Math.max(0, Math.min(maxOverlap, parseInput(knowledgeChunkOverlapInput, 200)));
  if (knowledgeChunkOverlapInput.value.trim() && parseInput(knowledgeChunkOverlapInput, overlap) !== overlap) {
    knowledgeChunkOverlapInput.value = String(overlap);
  }
}

knowledgeChunkSizeInput?.addEventListener('input', enforceKnowledgeChunkInputLimits);
knowledgeChunkOverlapInput?.addEventListener('input', enforceKnowledgeChunkInputLimits);
enforceKnowledgeChunkInputLimits();

/**
 * Returns the current snippet size and overlap, constrained to accepted limits.
 *
 * @returns {{chunk_size: number, chunk_overlap: number}} Ingestion chunk settings.
 * @throws {Error} If overlap is not smaller than the snippet size.
 */
function getKnowledgeChunkSettings() {
  enforceKnowledgeChunkInputLimits();
  const read = (input, fallback, min, max) => {
    const value = Number.parseInt(input?.value ?? String(fallback), 10);
    return Number.isFinite(value) ? Math.max(min, Math.min(max, value)) : fallback;
  };
  const chunkSize = read(knowledgeChunkSizeInput, 2000, 1, MAX_KNOWLEDGE_CHUNK_SIZE);
  const chunkOverlap = read(knowledgeChunkOverlapInput, 200, 0, MAX_KNOWLEDGE_CHUNK_SIZE - 1);
  if (chunkOverlap >= chunkSize) throw new Error('Chunk overlap must be smaller than chunk size.');
  return {chunk_size: chunkSize, chunk_overlap: chunkOverlap};
}

/**
 * Requests cancellation of the active Knowledge ingestion job.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function stopKnowledgeIngestion() {
  if (!activeKnowledgeJobId && !activeKnowledgeIngestionOperation) return;
  const button = document.getElementById('stop-knowledge-job');
  if (button) {
    button.disabled = true;
    button.textContent = 'STOPPING…';
  }
  knowledgeJobStatus.textContent = 'Stop requested… finishing the current parser task or embedding chunk.';
  try {
    if (activeKnowledgeIngestionOperation) {
      await window.operationCoordinator.cancel(activeKnowledgeIngestionOperation, {abortRequest: false});
    } else {
      await knowledgeApi(`/api/knowledge/jobs/${encodeURIComponent(activeKnowledgeJobId)}/cancel`, {
        method: 'POST', body: '{}'
      });
    }
  } catch (error) {
    knowledgeJobStatus.textContent = error.message || String(error);
    if (button) {
      button.disabled = false;
      button.textContent = 'STOP';
    }
  }
}

/**
 * Ask how to resolve same-name files already stored in the destination topic.
 * A copy creates a distinct managed source; overwrite replaces only an
 * InvenLens-managed source and then retries the requested ingestion mode.
 *
 * @param {Object} detail - Duplicate conflict response from the ingest API.
 * @param {string} mode - Requested parse/embed mode, used for accurate wording.
 * @returns {Promise<boolean>} Whether ingestion should be retried.
 */
async function resolveKnowledgeFilenameConflicts(detail, mode) {
  const conflicts = Array.isArray(detail?.conflicts) ? detail.conflicts : [];
  if (!conflicts.length) return false;
  const safe = value => escapeHtml(String(value ?? ''));
  const operationText = mode === 'parse' ? 'parse it again'
    : mode === 'embed' ? 'embed it again' : 'parse and embed it again';
  const dialogId = 'knowledge-duplicate-ingestion-dialog';
  let dialog = document.getElementById(dialogId);
  if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.id = dialogId;
    dialog.className = 'knowledge-duplicate-import-dialog';
    document.body.appendChild(dialog);
  }
  dialog.innerHTML = `
    <form method="dialog" class="knowledge-duplicate-import-modal">
      <header class="knowledge-modal-header">
        <div>
          <h2>File already exists in this topic</h2>
          <p>InvenLens found a file with the same name in the selected topic. Choose what to do with each selected file.</p>
        </div>
        <button class="icon-button" type="button" data-ingest-duplicate-cancel aria-label="Cancel ingestion">×</button>
      </header>
      <p class="knowledge-duplicate-group-existing">
        <strong>Create a separate copy:</strong> keep the existing file and process a new copy. 
        <strong>Overwrite:</strong> replace the stored file and ${safe(operationText)}. Overwriting changes the managed source used by every topic or library that references it. External originals are never overwritten.
      </p>
      <div class="knowledge-duplicate-groups">
        ${conflicts.map((item, index) => `
          <section class="knowledge-duplicate-group">
            <div class="knowledge-duplicate-group-title">${safe(item.file_name || item.path)}</div>
            <div class="knowledge-duplicate-group-existing">Already stored in ${safe(item.topic_name || 'the selected topic')}:<br>${safe(item.existing_path)}</div>
            ${!item.overwrite_allowed
              ? '<div class="knowledge-duplicate-group-meta">Overwrite is unavailable because the existing file is outside InvenLens-managed imports. You can create a separate copy.</div>'
              : (mode === 'embed' && /\.pdf$/i.test(String(item.path || ''))
                ? '<div class="knowledge-duplicate-group-meta">A PDF overwrite would make its parsed TXT sidecar stale. Use Parse and Embed to replace and rebuild it, or create a separate copy.</div>' : '')}
            <label>What should InvenLens do?
              <select data-ingest-duplicate-index="${index}">
                <option value="" selected disabled>Choose an action</option>
                <option value="copy">Create a separate copy and process it</option>
                ${item.overwrite_allowed && !(mode === 'embed' && /\.pdf$/i.test(String(item.path || ''))) ? `<option value="overwrite">Overwrite existing file and ${safe(operationText)}</option>` : ''}
              </select>
            </label>
          </section>`).join('')}
      </div>
      <footer class="knowledge-duplicate-actions">
        <button type="button" class="secondary-button" data-ingest-duplicate-cancel>Cancel ${mode === 'parse' ? 'parsing' : mode === 'embed' ? 'embedding' : 'Parse and Embed'}</button>
        <button type="button" class="primary-button" data-ingest-duplicate-continue disabled>Continue</button>
      </footer>
    </form>`;

  const selects = [...dialog.querySelectorAll('[data-ingest-duplicate-index]')];
  const continueButton = dialog.querySelector('[data-ingest-duplicate-continue]');
  const updateContinueState = () => {
    if (continueButton) continueButton.disabled = selects.some(select => !select.value);
  };
  selects.forEach(select => select.addEventListener('change', updateContinueState));

  const decisions = await new Promise(resolve => {
    let settled = false;
    const finish = value => {
      if (settled) return;
      settled = true;
      if (dialog.open) dialog.close();
      resolve(value);
    };
    dialog.querySelectorAll('[data-ingest-duplicate-cancel]').forEach(button => {
      button.addEventListener('click', () => finish(null), {once: true});
    });
    continueButton?.addEventListener('click', () => {
      finish(selects.map((select, index) => ({
        incoming_path: String(conflicts[index].path),
        existing_path: String(conflicts[index].existing_path),
        topic_id: conflicts[index].topic_id || null,
        action: select.value,
      })));
    }, {once: true});
    dialog.addEventListener('cancel', event => {
      event.preventDefault();
      finish(null);
    }, {once: true});
    dialog.addEventListener('close', () => finish(null), {once: true});
    dialog.showModal();
  });
  if (!decisions) {
    knowledgeJobStatus.textContent = 'Ingestion cancelled. No existing files were changed.';
    return false;
  }

  const resolved = await knowledgeApi('/api/knowledge/ingest/resolve-duplicates', {
    method: 'POST',
    body: JSON.stringify({library_id: ingestLibrarySelect.value, mode, decisions}),
  });
  const replacements = new Map(Object.entries(resolved.path_map || {}).map(
    ([incoming, destination]) => [String(incoming).toLowerCase(), String(destination)]
  ));
  selectedKnowledgePaths = [...new Set(selectedKnowledgePaths.map(path =>
    replacements.get(String(path).toLowerCase()) || path
  ))];
  const mergedEntries = new Map();
  for (const entry of selectedKnowledgeEntries) {
    const nextPath = replacements.get(String(entry.path).toLowerCase());
    const updated = nextPath ? {
      ...entry, path: nextPath, name: nextPath.split(/[\\/]/).pop(),
      status: 'Ready to process', progress: '—',
    } : entry;
    const key = String(updated.path).toLowerCase();
    const prior = mergedEntries.get(key);
    mergedEntries.set(key, prior ? {...prior, ...updated, selected: Boolean(prior.selected || updated.selected)} : updated);
  }
  selectedKnowledgeEntries = [...mergedEntries.values()].sort(
    (a, b) => String(a.path).localeCompare(String(b.path))
  );
  await scanKnowledgePaths(selectedKnowledgePaths, {selectNew: false});
  const copies = (resolved.results || []).filter(item => item.action === 'copy').length;
  const overwritten = (resolved.results || []).filter(item => item.action === 'overwrite').length;
  knowledgeJobStatus.textContent = `Duplicate decisions applied: ${copies} separate copy/copies created; ${overwritten} existing file(s) overwritten. Retrying ${mode.replaceAll('_', ' ')}…`;
  return true;
}

/**
 * Starts the selected PDF parsing, TXT ingestion, or embedding workflow.
 *
 * @param {string} mode - Requested operation mode.
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function startKnowledgeIngestion(mode) {
  const refreshAllMode = mode === 'refresh_all';
  const visibleEntries = selectedKnowledgeEntries.filter(entry => !excludedKnowledgePaths.has(String(entry.path).toLowerCase()));
  const checkedEntries = visibleEntries.filter(entry => entry.selected === true);
  if (!refreshAllMode && !checkedEntries.length) {
    knowledgeJobStatus.textContent = 'Select at least one file in the queue before starting ingestion.';
    return;
  }

  // Refresh all is embedder-scoped and intentionally ignores the transient
  // queue checkboxes. Normal ingestion remains restricted to checked rows.
  const ingestionEntries = refreshAllMode ? [] : checkedEntries.filter(entry => {
    if (mode === 'parse') return entry.type === 'PDF' && entry.valid !== false;
    if (mode === 'embed') return entry.type === 'TXT' || (entry.type === 'PDF' && entry.txt_exists);
    return entry.type === 'TXT' || (entry.type === 'PDF' && entry.valid !== false);
  });
  const ingestionPaths = [...new Set(ingestionEntries.map(entry => String(entry.path)))];
  if (!refreshAllMode && !ingestionPaths.length) {
    knowledgeJobStatus.textContent = mode === 'parse'
      ? 'Select at least one valid PDF to parse.'
      : mode === 'embed'
        ? 'Select a prepared TXT file or a PDF with an existing TXT sidecar to embed.'
        : 'Select at least one valid PDF or TXT file to parse and embed.';
    return;
  }
  knowledgeJobRunning = true;
  updateKnowledgeModeButtons();
  const modeLabels = {
    parse_and_embed: 'Parse and embed', parse: 'Parse', embed: 'Embed',
    refresh_all: 'Refresh all documents',
  };
  knowledgeJobStatus.textContent = `Queueing ${modeLabels[mode]}…`;
  knowledgeJobProgress.hidden = true;
  knowledgeJobProgress.value = 0;
  knowledgePdfProgressLabel.hidden = true;
  knowledgeEmbeddingProgress.hidden = true;
  knowledgeEmbeddingProgress.value = 0;
  knowledgeEmbeddingProgressLabel.hidden = true;
  knowledgeJobDetails.textContent = '';
  let retryAfterDuplicateResolution = false;
  let operation = null;
  try {
    const coordinator = window.operationCoordinator;
    if (!coordinator) throw new Error('Shared operation coordinator is unavailable.');
    operation = await coordinator.start('knowledge.ingestion', {scope: 'knowledge.ingestion'});
    activeKnowledgeIngestionOperation = operation;
    updateKnowledgeModeButtons();
    const ingestBody = refreshAllMode
      ? JSON.stringify({parser_config: getPdfParserSettings()})
      : JSON.stringify({
          // Send only checked queue rows. Unchecked files are never reintroduced
          // by a selected folder or import batch path.
          paths: ingestionPaths, exclude_paths: [...excludedKnowledgePaths],
          library_id: ingestLibrarySelect.value, topic_id: ingestTopicSelect.value || null, mode,
          parser_config: getPdfParserSettings(),
          ...getKnowledgeChunkSettings()
        });
    const ingestUrl = refreshAllMode
      ? `/api/knowledge/libraries/${encodeURIComponent(ingestLibrarySelect.value)}/refresh-all`
      : '/api/knowledge/ingest';
    let started;
    try {
      const {response} = await coordinator.request(operation, ingestUrl, {
        method: 'POST', body: ingestBody,
      });
      started = await readApiJson(response, 'Could not queue Knowledge ingestion.');
    } catch (submissionError) {
      // Do not retry the POST: the server may already have queued the work.
      // Recover the durable job by operation ID instead.
      if (operation.cancelRequested || submissionError?.name === 'AbortError') {
        const state = await waitForKnowledgeIngestionOperation(operation);
        knowledgeJobStatus.textContent = state.message || 'Ingestion stopped before queueing.';
        return;
      }
      if (submissionError.payload?.detail?.code === 'duplicate_filename'
          || submissionError.status === 400 || submissionError.status === 409
          || !operation.dispatched) {
        throw submissionError;
      }
      knowledgeJobStatus.textContent = 'Ingestion response lost; recovering the queued job…';
      const recovered = await recoverKnowledgeIngestionSubmission(operation);
      if (!recovered.job) {
        const state = recovered.operationState || await coordinator.status(operation);
        if (state.status === 'cancelled') {
          knowledgeJobStatus.textContent = state.message || 'Ingestion stopped before queueing.';
          return;
        }
        throw new Error(state.message || 'The ingestion request did not create a job.');
      }
      started = {job_id: recovered.job.id};
    }
    activeKnowledgeJobId = started.job_id;
    const stopButton = document.getElementById('stop-knowledge-job');
    if (stopButton) {
      stopButton.disabled = Boolean(operation.cancelRequested);
      stopButton.textContent = operation.cancelRequested ? 'STOPPING…' : 'STOP';
    }
    updateKnowledgeModeButtons();
    let job;
    do {
      await delay(1000);
      job = await knowledgeApi(`/api/knowledge/jobs/${encodeURIComponent(started.job_id)}`);
      const resultsByPath = new Map((job.results || []).map(item => [String(item.path).toLowerCase(), item]));
      const activePath = String(job.details?.current_path || '').toLowerCase();
      const phaseCompleted = Number(job.phase_completed || 0);
      const phaseTotal = Math.max(1, Number(job.phase_total || 1));
      const currentPhase = String(job.phase || '');
      selectedKnowledgeEntries = selectedKnowledgeEntries.map(entry => {
        const entryPath = String(entry.path).toLowerCase();
        const result = resultsByPath.get(entryPath);
        if (result) {
          const resultStatus = result.status === 'indexed' ? 'Embedded' :
            result.status === 'unchanged' ? 'Unchanged — skipped' :
            result.status === 'parsed' ? 'Parsed — TXT ready' :
            result.status === 'error' ? `Error: ${result.error || ''}` : result.status;
          return {...entry, status: resultStatus,
            progress: ['indexed', 'unchanged', 'parsed'].includes(result.status) ? '100%' : entry.progress};
        }
        if (!activePath || entryPath !== activePath) return entry;
        const details = job.details || {};
        const isPdfPhase = currentPhase.startsWith('pdf_');
        const isEmbedding = ['embedding', 'vector_commit', 'indexed'].includes(currentPhase);
        const fileChunksDone = Number(details.file_chunks_completed || 0);
        const fileChunksTotal = Number(details.file_total_chunks || 0);
        const progress = isPdfPhase
          ? `${phaseCompleted.toLocaleString()}/${phaseTotal.toLocaleString()} pages`
          : isEmbedding ? `${fileChunksDone.toLocaleString()}/${fileChunksTotal.toLocaleString()} chunks`
          : currentPhase === 'vector_commit' ? 'Saving vectors…' : entry.progress;
        return {...entry, status: job.message || currentPhase, progress,
          images_saved: details.images_saved ?? entry.images_saved ?? 0,
          drawings_saved: details.drawings_saved ?? entry.drawings_saved ?? 0,
          formulas_saved: details.formulas_saved ?? entry.formulas_saved ?? 0};
      });
      renderKnowledgeQueue();
      knowledgeJobStatus.textContent = `${modeLabels[mode]} · ${job.status}: ${job.completed_items}/${job.total_items} files · ${job.current_item || ''}`;
      const phase = String(job.phase || '');
      const details = job.details || {};
      const terminal = ['completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'].includes(job.status);
      const isPdfPhase = phase.startsWith('pdf_');
      const isEmbeddingPhase = ['chunk_counting', 'embedding', 'vector_commit', 'indexed'].includes(phase) ||
        (phase === 'error' && Number(details.total_chunks || 0) > 0);
      knowledgeJobProgress.hidden = !isPdfPhase && !(terminal && mode !== 'embed' && Number(job.details?.parsed || 0) > 0);
      knowledgePdfProgressLabel.hidden = knowledgeJobProgress.hidden;
      if (!knowledgeJobProgress.hidden) {
        knowledgeJobProgress.value = terminal ? 100 : Number(job.phase_percent || 0);
      }
      knowledgeEmbeddingProgress.hidden = !isEmbeddingPhase && !(terminal && Number(details.total_chunks || 0) > 0);
      knowledgeEmbeddingProgressLabel.hidden = knowledgeEmbeddingProgress.hidden;
      if (!knowledgeEmbeddingProgress.hidden) {
        const embeddingDone = Number(details.chunks_completed || 0);
        const embeddingTotal = Number(details.total_chunks || 0);
        knowledgeEmbeddingProgress.value = terminal
          ? (job.status === 'completed' ? 100 : (embeddingTotal > 0 ? Math.min(100, embeddingDone * 100 / embeddingTotal) : 0))
          : Number(job.phase_percent || 0);
        knowledgeEmbeddingProgressLabel.textContent = phase === 'chunk_counting'
          ? `Preparing ${details.embedding_scope === 'file' ? 'file' : 'job'} · counting chunks (${phaseCompleted}/${phaseTotal} files)`
          : (details.embedding_scope_label || 'Embedding');
      }
      const throughputLabel = isPdfPhase ? 'PDF parsing' : 'Embedding';
      const throughputUnit = isPdfPhase ? 'pages/s' : 'chunks/s';
      const embeddingLine = details.embedding_seconds !== undefined
        ? `Embedding: ${Number(details.embedding_seconds).toFixed(1)} s total` +
          (details.average_embedding_ms !== undefined ? ` · ${Number(details.average_embedding_ms).toFixed(1)} ms/chunk average` : '') +
          `\nLanceDB writes: ${Number(details.lancedb_write_seconds || 0).toFixed(1)} s` : '';
      const stats = details.stats || {};
      const pdfCounts = isPdfPhase && (details.images_saved !== undefined || stats.images_saved !== undefined)
        ? `Extracted: ${Number(details.images_saved ?? stats.images_saved ?? 0)} images · ` +
          `${Number(details.drawings_saved ?? stats.drawings_saved ?? 0)} drawings · ` +
          `${Number(details.formulas_saved ?? stats.formulas_saved ?? 0)} formulas` : '';
      const modelLine = details.embedding_model
        ? `Embedder: ${details.embedding_model} · CPU threads: ${details.cpu_threads} · ` +
          `batch/ubatch: ${details.n_batch}/${details.n_ubatch}` : '';
      const chunkLine = details.total_chunks !== undefined
        ? `Input: ${Number(details.text_characters || 0).toLocaleString()} chars · ` +
          `${Number(details.total_chunks).toLocaleString()} chunks to embed` +
          (Number(details.chunks_skipped_existing || 0) > 0
            ? ` · ${Number(details.chunks_skipped_existing).toLocaleString()} already indexed` : '') +
          ` · ${Number(details.chunk_size || 0)} chars / ${Number(details.chunk_overlap || 0)} overlap` : '';
      const eta = details.estimated_remaining_seconds;
      const warningLines = Array.isArray(details.warnings)
        ? details.warnings.map(value => String(value || '').trim()).filter(Boolean) : [];
      knowledgeJobDetails.textContent = [
        phase ? `Stage: ${phase.replaceAll('_', ' ')}` : '', job.message || '',
        ...warningLines,
        job.rate_per_second > 0 ? `${throughputLabel}: ${Number(job.rate_per_second).toFixed(2)} ${throughputUnit}` : '',
        job.elapsed_seconds > 0 ? `Elapsed: ${formatKnowledgeDuration(job.elapsed_seconds)}` : '',
        eta !== undefined && eta !== null && Number.isFinite(Number(eta))
          ? `Estimated remaining: ${formatKnowledgeDuration(eta)}` : '',
        pdfCounts, modelLine, chunkLine, embeddingLine
      ].filter(Boolean).join('\n');
    } while (!['completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'].includes(job.status));
    const operationState = await waitForKnowledgeIngestionOperation(operation);
    if (job.status === 'cancelled') knowledgeJobStatus.textContent = job.message || 'Stopped by user.';
    else if (operationState.status === 'cancelled') {
      knowledgeJobStatus.textContent = operationState.message || job.message || 'Stopped by user.';
    } else if (operationState.status === 'failed' && job.status !== 'failed') {
      knowledgeJobStatus.textContent = operationState.message || 'Ingestion worker failed.';
    }
    if (job.status === 'interrupted') knowledgeJobStatus.textContent = job.message || 'Application stopped before this job finished. Select the files to run it again.';
    if (job.errors?.length) {
      knowledgeJobStatus.textContent += ` · ${job.errors.length} error(s)`;
      knowledgeJobDetails.textContent += `\n${job.errors.slice(0, 3).join('\n')}`;
    }
    // Refresh sidecar existence after Parse so Embed is immediately available.
    if (selectedKnowledgePaths.length) {
      try { await scanKnowledgePaths(selectedKnowledgePaths); }
      catch (scanError) { knowledgeJobDetails.textContent += `\nQueue refresh: ${scanError.message}`; }
    }
    await refreshKnowledgeStatus();
    if (knowledgeChatState?.library_id === ingestLibrarySelect.value) await loadKnowledgeTree(ingestLibrarySelect.value);
    if (knowledgeManagerLibraryId === ingestLibrarySelect.value) await loadKnowledgeManagerTree(ingestLibrarySelect.value);
  } catch (error) {
    const detail = error.payload?.detail;
    if (error.status === 409 && detail?.code === 'duplicate_filename') {
      try {
        retryAfterDuplicateResolution = await resolveKnowledgeFilenameConflicts(detail, mode);
      } catch (renameError) {
        knowledgeJobStatus.textContent = `Could not rename the incoming file: ${renameError.message || renameError}`;
      }
    } else {
      knowledgeJobStatus.textContent = error.message || String(error);
    }
  } finally {
    if (operation && !operation.dispatched) {
      try { await window.operationCoordinator.finish(operation, 'failed', 'Ingestion was not dispatched.'); }
      catch (_) { /* no worker owns this operation */ }
    }
    activeKnowledgeJobId = null;
    if (activeKnowledgeIngestionOperation === operation) activeKnowledgeIngestionOperation = null;
    knowledgeJobRunning = false;
    const stopButton = document.getElementById('stop-knowledge-job');
    if (stopButton) {
      stopButton.disabled = false;
      stopButton.textContent = 'STOP';
    }
    updateKnowledgeModeButtons();
    renderKnowledgeQueue();
  }
  if (retryAfterDuplicateResolution) await startKnowledgeIngestion(mode);
}


/**
 * Confirm and start a destructive rebuild for the selected library's assigned embedder.
 * @returns {Promise<void>} Resolves after the refresh job is submitted or cancelled.
 */
async function startKnowledgeRefreshAllDocuments() {
  const libraryId = String(ingestLibrarySelect?.value || '').trim();
  if (!libraryId) {
    knowledgeJobStatus.textContent = 'Select a library before refreshing its documents.';
    return;
  }
  const libraryName = ingestLibrarySelect.selectedOptions?.[0]?.textContent?.trim() || libraryId;
  const accepted = window.confirm(
    `Refresh all documents for "${libraryName}" and its assigned embedder?\n\n` +
    'Every PDF will be reparsed using the current PDF parser settings. All saved per-file chunk-size/overlap profiles will be rebuilt using this exact embedder. Other libraries assigned to the same embedder share this vector database and will be included. Parsed-only files that were never indexed with this embedder are excluded.\n\n' +
    'The existing vector table will be replaced with the current database structure. Original PDF/TXT files will not be deleted. If the refresh is interrupted, the index will be incomplete; run Refresh all documents again.\n\n' +
    'Continue?'
  );
  if (!accepted) return;
  await startKnowledgeIngestion('refresh_all');
}

// Library Management has its own scope; browsing it does not change the active chat.
knowledgeManagerLibrarySelect?.addEventListener('change', async () => {
  knowledgeManagerLibraryUserSelected = true;
  knowledgeManagerLibraryId = knowledgeManagerLibrarySelect.value;
  setKnowledgeManagerTopicTarget('');
  try {
    await loadKnowledgeManagerTree(knowledgeManagerLibraryId);
  } catch (error) {
    knowledgeJobStatus.textContent = error.message || String(error);
  }
});
knowledgeManagerTopicSelect?.addEventListener('change', () => {
  setKnowledgeManagerTopicTarget(knowledgeManagerTopicSelect.value);
  renderKnowledgeTree();
});

// Library selection belongs to the active chat and is persisted independently.
knowledgeLibrarySelect?.addEventListener('change', async () => {
  if (!knowledgeChatState) return;
  const previousLibraryId = knowledgeChatState.library_id;
  const nextLibraryId = knowledgeLibrarySelect.value;
  knowledgeLibrarySelect.disabled = true;
  try {
    // Activate first so the matching embedder and isolated LanceDB are ready
    // before this library becomes the active retrieval context.
    const activated = await knowledgeApi(
      `/api/knowledge/libraries/${encodeURIComponent(nextLibraryId)}/activate`,
      {method: 'POST', body: JSON.stringify({n_gpu_layers: null})}
    );
    knowledgeChatState.library_id = nextLibraryId;
    knowledgeChatState.selection = [];
    knowledgeChatState.profiles = [];
    if (activated.embedder_id && knowledgeEmbedderSelect) {
      knowledgeEmbedderSelect.value = activated.embedder_id;
      if (typeof refreshKnowledgeEmbedderControls === 'function') {
        refreshKnowledgeEmbedderControls({active_embedder_id: activated.embedder_id});
      }
    }
    knowledgeEmbedderLoaded = true;
    updateKnowledgeModeButtons();
    ingestLibrarySelect.value = nextLibraryId;
    ingestKnowledgeTree = null;
    await saveKnowledgeChatSettings({strict: true});
    await loadKnowledgeTree(nextLibraryId);
    await refreshKnowledgeStatus();
    knowledgeJobStatus.textContent = `Active library: ${activated.library_name || nextLibraryId} · `
      + `Embedder: ${activated.embedder_name || 'registered model'} · isolated vector database ready.`;
  } catch (error) {
    knowledgeChatState.library_id = previousLibraryId;
    knowledgeLibrarySelect.value = previousLibraryId || '';
    knowledgeJobStatus.textContent = `Could not switch library: ${error.message || error}`;
  } finally {
    knowledgeLibrarySelect.disabled = false;
  }
});
ingestLibrarySelect?.addEventListener('change', async () => {
  // The parser target selects the embedder profile as well as the destination
  // library. The chat scope and independently selected management library are
  // deliberately left untouched.
  const target = ingestLibrarySelect.value;
  try {
    const activated = await knowledgeApi(
      `/api/knowledge/libraries/${encodeURIComponent(target)}/activate`,
      {method: 'POST', body: JSON.stringify({n_gpu_layers: null})}
    );
    ingestKnowledgeTree = await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(target)}/tree`);
    renderIngestTopicOptions(ingestKnowledgeTree);
    if (activated.embedder_id) {
      if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = activated.embedder_id;
      if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = activated.embedder_id;
      if (typeof refreshKnowledgeEmbedderControls === 'function') {
        refreshKnowledgeEmbedderControls({active_embedder_id: activated.embedder_id});
      }
      knowledgeEmbedderLoaded = true;
      knowledgeEmbedderStatus.textContent = `Active parser profile: ${activated.embedder_name} · ${activated.library_name} · ready for embedding`;
      updateKnowledgeModeButtons();
      await refreshKnowledgeStatus();
      if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = activated.embedder_id;
      if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = activated.embedder_id;
    }
  } catch (error) {
    knowledgeJobStatus.textContent = `Could not activate parser library: ${error.message || error}`;
  }
});
document.getElementById('chat-use-knowledge')?.addEventListener('change', async event => {
  if (!knowledgeChatState) return;
  if (typeof updateQueryExpansionHint === 'function') updateQueryExpansionHint();
  try {
    // Save an edit against the old model revision before changing the mode.
    // The server then recomputes the display from the template only when this
    // chat has not been edited; an edited prompt remains unchanged across toggles.
    await persistSystemPrompt();
    knowledgeChatState.enabled = event.target.checked;
    await saveKnowledgeChatSettings({strict: true});
    await loadSystemPrompt();
  } catch (error) {
    runtimeElement.textContent = error.message || String(error);
  }
});
document.getElementById('chat-use-reranker')?.addEventListener('change', event => {
  if (!knowledgeChatState) return;
  knowledgeChatState.use_reranker = event.target.checked;
  syncKnowledgePlagiarismControls();
  saveKnowledgeChatSettings();
});
document.getElementById('chat-use-plagiarism')?.addEventListener('change', event => {
  if (!knowledgeChatState) return;
  knowledgeChatState.plagiarism_enabled = event.target.checked;
  syncKnowledgePlagiarismControls();
  saveKnowledgeChatSettings({strict: true}).catch(error => {
    runtimeElement.textContent = error.message || String(error);
  });
});

for (const [elementId, settingKey, label] of [
  ['chat-plagiarism-max-distance', 'plagiarism_max_distance', 'Maximum cosine distance'],
  ['chat-plagiarism-min-score', 'plagiarism_min_reranker_score', 'Minimum reranker score'],
]) {
  document.getElementById(elementId)?.addEventListener('change', event => {
    if (!knowledgeChatState) return;
    const value = Number(event.target.value);
    const minimum = settingKey === 'plagiarism_max_distance' ? 0 : -100;
    const maximum = settingKey === 'plagiarism_max_distance' ? 2 : 100;
    if (!Number.isFinite(value) || value < minimum || value > maximum) {
      event.target.setCustomValidity(`${label} must be between ${minimum} and ${maximum}.`);
      event.target.reportValidity();
      return;
    }
    event.target.setCustomValidity('');
    knowledgeChatState[settingKey] = value;
    saveKnowledgeChatSettings({strict: true}).catch(error => {
      runtimeElement.textContent = error.message || String(error);
    });
  });
}
/**
 * Commits the two per-query Top-K values, keeping Embedder Top K >= Reranker Top K.
 *
 * @param {'result'|'candidate'} changed - The control that initiated the change.
 * @returns {void} No value.
 */
function commitKnowledgeTopK(changed) {
  if (!knowledgeChatState) return;
  const resultInput = document.getElementById('chat-result-count');
  const candidateInput = document.getElementById('chat-candidate-count');
  if (!resultInput || !candidateInput) return;

  const parseInteger = (input, label) => {
    const raw = String(input.value || '').trim();
    if (!/^\d+$/.test(raw)) {
      input.setCustomValidity(`${label} must be a whole number from 1 to 1000.`);
      input.reportValidity();
      return null;
    }
    const value = Number(raw);
    if (!Number.isInteger(value) || value < 1 || value > 1000) {
      input.setCustomValidity(`${label} must be a whole number from 1 to 1000.`);
      input.reportValidity();
      return null;
    }
    input.setCustomValidity('');
    return value;
  };

  let resultCount = parseInteger(resultInput, 'Reranker Top K');
  let candidateCount = parseInteger(candidateInput, 'Embedder Top K');
  if (resultCount === null || candidateCount === null) return;

  if (candidateCount < resultCount) {
    // The embedder must provide at least as many candidates as the reranker
    // is asked to retain. Preserve the user's newly entered value by raising
    // the other field only when necessary.
    if (changed === 'candidate') resultCount = candidateCount;
    else candidateCount = resultCount;
  }

  resultInput.value = String(resultCount);
  candidateInput.value = String(candidateCount);

  knowledgeChatState.result_count = resultCount;
  knowledgeChatState.candidate_count = candidateCount;
  saveKnowledgeChatSettings();
}

const rerankerTopKInput = document.getElementById('chat-result-count');
const embedderTopKInput = document.getElementById('chat-candidate-count');
rerankerTopKInput?.addEventListener('change', () => commitKnowledgeTopK('result'));
embedderTopKInput?.addEventListener('change', () => commitKnowledgeTopK('candidate'));
[rerankerTopKInput, embedderTopKInput].forEach(input => {
  input?.addEventListener('input', () => {
    input.setCustomValidity('');
    const control = input.closest('[data-top-k-control]');
    if (control) syncKnowledgeTopKOptions(control);
  });
});

/**
 * Updates the selected styling and accessibility state for preset options.
 *
 * @param {HTMLElement} control - Top-K combobox wrapper.
 * @returns {void} No value.
 */
function syncKnowledgeTopKOptions(control) {
  const input = control.querySelector('input');
  if (!input) return;
  control.querySelectorAll('[data-top-k-option]').forEach(option => {
    option.setAttribute('aria-selected', String(option.dataset.topKOption === input.value.trim()));
  });
}

/**
 * Opens or closes a Top-K preset menu and synchronizes its accessibility state.
 *
 * @param {HTMLElement} control - Top-K combobox wrapper.
 * @param {boolean} open - Whether the menu should be visible.
 * @returns {void} No value.
 */
function setKnowledgeTopKMenuOpen(control, open) {
  const input = control.querySelector('input');
  const toggle = control.querySelector('.knowledge-top-k-toggle');
  const menu = control.querySelector('.knowledge-top-k-menu');
  if (!input || !toggle || !menu) return;

  menu.hidden = !open;
  control.classList.toggle('is-open', open);
  input.setAttribute('aria-expanded', String(open));
  toggle.setAttribute('aria-expanded', String(open));
  toggle.setAttribute('aria-label', open ? 'Hide Top K presets' : `Show ${input.getAttribute('aria-label')} presets`);
  toggle.title = open ? 'Hide preset values' : 'Show preset values';
  if (open) syncKnowledgeTopKOptions(control);
}

/**
 * Closes every open Top-K menu except an optional active control.
 *
 * @param {HTMLElement|null} except - Control that should remain open.
 * @returns {void} No value.
 */
function closeKnowledgeTopKMenus(except = null) {
  document.querySelectorAll('[data-top-k-control].is-open').forEach(control => {
    if (control !== except) setKnowledgeTopKMenuOpen(control, false);
  });
}

/**
 * Opens a preset menu and optionally moves keyboard focus to an option.
 *
 * @param {HTMLElement} control - Top-K combobox wrapper.
 * @param {number} direction - Focus direction, either 1 or -1.
 * @returns {void} No value.
 */
function openKnowledgeTopKMenu(control, direction = 0) {
  closeKnowledgeTopKMenus(control);
  setKnowledgeTopKMenuOpen(control, true);
  if (!direction) return;

  const options = [...control.querySelectorAll('[data-top-k-option]')];
  const input = control.querySelector('input');
  const selectedIndex = options.findIndex(option => option.dataset.topKOption === input?.value.trim());
  const index = selectedIndex >= 0 ? selectedIndex : (direction > 0 ? 0 : options.length - 1);
  options[index]?.focus({preventScroll: true});
}

document.querySelectorAll('[data-top-k-control]').forEach(control => {
  const input = control.querySelector('input');
  const toggle = control.querySelector('.knowledge-top-k-toggle');
  const menu = control.querySelector('.knowledge-top-k-menu');
  if (!input || !toggle || !menu) return;

  toggle.addEventListener('click', () => {
    const shouldOpen = menu.hidden;
    if (shouldOpen) openKnowledgeTopKMenu(control);
    else setKnowledgeTopKMenuOpen(control, false);
  });

  input.addEventListener('keydown', event => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      openKnowledgeTopKMenu(control, event.key === 'ArrowDown' ? 1 : -1);
    } else if (event.key === 'Escape' && !menu.hidden) {
      event.preventDefault();
      setKnowledgeTopKMenuOpen(control, false);
    }
  });

  menu.addEventListener('click', event => {
    const option = event.target.closest('[data-top-k-option]');
    if (!option || !menu.contains(option)) return;
    input.value = option.dataset.topKOption;
    input.setCustomValidity('');
    setKnowledgeTopKMenuOpen(control, false);
    input.focus({preventScroll: true});
    commitKnowledgeTopK(input.id === 'chat-result-count' ? 'result' : 'candidate');
  });

  menu.addEventListener('pointerdown', event => {
    if (event.target.closest('[data-top-k-option]')) event.preventDefault();
  });

  menu.addEventListener('keydown', event => {
    const options = [...menu.querySelectorAll('[data-top-k-option]')];
    const currentIndex = options.indexOf(document.activeElement);
    let nextIndex = currentIndex;
    if (event.key === 'ArrowDown') nextIndex = Math.min(options.length - 1, currentIndex + 1);
    else if (event.key === 'ArrowUp') nextIndex = Math.max(0, currentIndex - 1);
    else if (event.key === 'Home') nextIndex = 0;
    else if (event.key === 'End') nextIndex = options.length - 1;
    else if (event.key === 'Escape') {
      event.preventDefault();
      setKnowledgeTopKMenuOpen(control, false);
      input.focus({preventScroll: true});
      return;
    } else {
      return;
    }
    event.preventDefault();
    options[nextIndex]?.focus({preventScroll: true});
  });

  syncKnowledgeTopKOptions(control);
});

document.addEventListener('pointerdown', event => {
  if (event.target.closest?.('[data-top-k-control]')) return;
  closeKnowledgeTopKMenus();
});
document.getElementById('rename-knowledge-library')?.addEventListener('click', () => renameKnowledgeLibrary().catch(error => { knowledgeJobStatus.textContent = error.message; }));
document.getElementById('delete-knowledge-library')?.addEventListener('click', () => deleteKnowledgeLibrary().catch(error => { knowledgeJobStatus.textContent = error.message; }));
document.getElementById('clear-knowledge-library')?.addEventListener('click', () => clearKnowledgeLibrary().catch(error => { knowledgeJobStatus.textContent = error.message; }));
document.getElementById('knowledge-garbage-collect')?.addEventListener('click', () => runKnowledgeGarbageCollection().catch(error => {
  document.getElementById('knowledge-maintenance-status').textContent = error.message || String(error);
}));
document.getElementById('knowledge-vector-maintenance')?.addEventListener('click', () => runKnowledgeVectorMaintenance(false).catch(error => {
  document.getElementById('knowledge-maintenance-status').textContent = error.message || String(error);
}));
document.getElementById('create-knowledge-topic')?.addEventListener('click', () => createKnowledgeTopic(
  knowledgeManagerTopicId || null, knowledgeManagerLibraryId, 'manager'
).catch(error => { knowledgeJobStatus.textContent = error.message; }));
document.getElementById('rename-knowledge-topic')?.addEventListener('click', () => renameSelectedKnowledgeTopic().catch(error => { knowledgeJobStatus.textContent = error.message; }));
document.getElementById('delete-knowledge-topic')?.addEventListener('click', () => {
  const checkedTopics = getCheckedKnowledgeTopicSelection();
  const operation = checkedTopics.rootIds.length
    ? deleteSelectedKnowledgeTopics()
    : deleteSelectedKnowledgeTopic();
  operation.catch(error => { knowledgeJobStatus.textContent = error.message; });
});
document.getElementById('browse-embedder')?.addEventListener('click', () => browseKnowledge('embedder').catch(error => { knowledgeEmbedderStatus.textContent = error.message; appendKnowledgeActivityLog('error', 'EMBEDDER BROWSE', error.message || error); }));
document.getElementById('browse-reranker')?.addEventListener('click', () => browseKnowledge('reranker').catch(error => { knowledgeRerankerStatus.textContent = error.message; appendKnowledgeActivityLog('error', 'RERANKER BROWSE', error.message || error); }));
document.getElementById('load-embedder')?.addEventListener('click', () => loadKnowledgeModel('embedder', 'gpu'));
document.getElementById('load-embedder-cpu')?.addEventListener('click', () => loadKnowledgeModel('embedder', 'cpu'));
document.getElementById('unload-embedder')?.addEventListener('click', async () => {
  try {
    const result = await runKnowledgeModelOperation(
      'knowledge.embedder.unload', 'embedder', knowledgeEmbedderStatus,
      ({request}) => request('/api/knowledge/models/embedder/unload', {method: 'POST', body: '{}'})
    );
    if (!result) {
      await refreshKnowledgeStatus();
      knowledgeEmbedderStatus.textContent += ' · Unload stopped before native cleanup.';
      updateKnowledgeModeButtons();
      return;
    }
    await refreshKnowledgeStatus();
    knowledgeEmbedderStatus.textContent = 'Not loaded';
    knowledgeEmbedderLoaded = false;
    updateKnowledgeModeButtons();
  } catch (error) {
    const failureMessage = error.message || String(error);
    try { await refreshKnowledgeStatus(); } catch (_) { /* retain the action error */ }
    knowledgeEmbedderStatus.textContent = `Could not unload embedder: ${failureMessage}`;
  }
});
document.getElementById('load-reranker')?.addEventListener('click', () => loadKnowledgeModel('reranker', 'gpu'));
document.getElementById('load-reranker-cpu')?.addEventListener('click', () => loadKnowledgeModel('reranker', 'cpu'));
document.getElementById('unload-reranker')?.addEventListener('click', async () => {
  try {
    const result = await runKnowledgeModelOperation(
      'knowledge.reranker.unload', 'reranker', knowledgeRerankerStatus,
      ({request}) => request('/api/knowledge/models/reranker/unload', {method: 'POST', body: '{}'})
    );
    await refreshKnowledgeStatus();
    if (!result) knowledgeRerankerStatus.textContent += ' · Unload stopped before native cleanup.';
    else knowledgeRerankerStatus.textContent = 'Not loaded';
    updateKnowledgeModeButtons();
  } catch (error) {
    const failureMessage = error.message || String(error);
    try { await refreshKnowledgeStatus(); } catch (_) { /* retain the action error */ }
    knowledgeRerankerStatus.textContent = `Could not unload reranker: ${failureMessage}`;
  }
});
document.getElementById('browse-knowledge-files')?.addEventListener('click', () => browseKnowledge('documents').catch(error => { knowledgeJobStatus.textContent = error.message; }));
document.getElementById('browse-knowledge-folder')?.addEventListener('click', () => browseKnowledge('folder').catch(error => { knowledgeJobStatus.textContent = error.message; }));
document.getElementById('run-parse-embed')?.addEventListener('click', () => startKnowledgeIngestion('parse_and_embed'));
document.getElementById('run-parse')?.addEventListener('click', () => startKnowledgeIngestion('parse'));
document.getElementById('run-embed')?.addEventListener('click', () => startKnowledgeIngestion('embed'));
document.getElementById('knowledge-refresh-all-documents')?.addEventListener('click', () => {
  startKnowledgeRefreshAllDocuments().catch(error => {
    knowledgeJobStatus.textContent = `Refresh all documents failed: ${error.message || error}`;
  });
});
document.getElementById('stop-knowledge-job')?.addEventListener('click', () => stopKnowledgeIngestion());
document.getElementById('remove-knowledge-selected')?.addEventListener('click', () => {
  for (const entry of selectedKnowledgeEntries) {
    if (entry.selected) excludedKnowledgePaths.add(String(entry.path).toLowerCase());
  }
  renderKnowledgeQueue();
});
document.getElementById('clear-knowledge-queue')?.addEventListener('click', () => {
  selectedKnowledgePaths = [];
  selectedKnowledgeEntries = [];
  excludedKnowledgePaths.clear();
  renderKnowledgeQueue();
  knowledgeJobStatus.textContent = 'Queue cleared.';
});
knowledgeQueueBody?.addEventListener('change', event => {
  const checkbox = event.target.closest('[data-queue-select]');
  if (!checkbox) return;
  const entry = selectedKnowledgeEntries.find(item => String(item.path).toLowerCase() === checkbox.dataset.queueSelect.toLowerCase());
  if (entry) entry.selected = checkbox.checked;
  updateKnowledgeModeButtons();
});
knowledgeQueueBody?.addEventListener('click', event => {
  const button = event.target.closest('[data-queue-remove]');
  if (!button) return;
  excludedKnowledgePaths.add(button.dataset.queueRemove.toLowerCase());
  renderKnowledgeQueue();
});

let knowledgeQueueDragDepth = 0;
/**
 * Checks whether a drag event contains files accepted by Knowledge ingestion.
 *
 * @param {Event} event - DOM event that triggered the operation.
 * @returns {*} Result of the operation.
 */
function isKnowledgeFileDrag(event) {
  return Array.from(event.dataTransfer?.types || []).includes('Files');
}
knowledgeQueueWrap?.addEventListener('dragenter', event => {
  if (!isKnowledgeFileDrag(event)) return;
  event.preventDefault();
  knowledgeQueueDragDepth += 1;
  knowledgeQueueWrap.classList.add('is-drag-over');
});
knowledgeQueueWrap?.addEventListener('dragover', event => {
  if (!isKnowledgeFileDrag(event)) return;
  event.preventDefault();
  if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
  knowledgeQueueWrap.classList.add('is-drag-over');
});
knowledgeQueueWrap?.addEventListener('dragleave', event => {
  if (!isKnowledgeFileDrag(event)) return;
  knowledgeQueueDragDepth = Math.max(0, knowledgeQueueDragDepth - 1);
  if (knowledgeQueueDragDepth === 0) knowledgeQueueWrap.classList.remove('is-drag-over');
});
knowledgeQueueWrap?.addEventListener('drop', event => {
  if (!isKnowledgeFileDrag(event)) return;
  event.preventDefault();
  knowledgeQueueDragDepth = 0;
  knowledgeQueueWrap.classList.remove('is-drag-over');
  collectKnowledgeDropEntries(event.dataTransfer)
    .then(uploadDroppedKnowledgeFiles)
    .catch(error => {
      knowledgeJobStatus.textContent = `File drop failed: ${error.message || String(error)}`;
    });
});

/**
 * Reloads and renders a Knowledge tree after a library change.
 *
 * @param {string} libraryId - Identifier of the Knowledge library.
 * @param {string} view - Knowledge tree view to update.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function reloadKnowledgeTreeView(libraryId, view) {
  if (view === 'manager') {
    await loadKnowledgeManagerTree(libraryId);
    if (knowledgeChatState?.library_id === libraryId) await loadKnowledgeTree(libraryId);
  } else {
    await loadKnowledgeTree(libraryId);
    if (knowledgeManagerLibraryId === libraryId) await loadKnowledgeManagerTree(libraryId);
  }
}

