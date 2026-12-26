/**
 * @fileoverview Chat generation, streaming, token status, message editing, and three-query review.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

const CHAT_OPERATION_SCOPE = 'chat-generation';
const LOW_CONTEXT_NOTICE_THRESHOLD = 256;

let appToastTimeoutId = null;
let contextNoticeChatId = null;
let lowContextNoticeActive = false;

/** Show a brief, accessible application notice without replacing chat status. */
function showAppToast(message, durationMs = 5200, variant = 'info') {
  const toast = document.getElementById('app-toast');
  if (!toast) return;
  if (appToastTimeoutId !== null) window.clearTimeout(appToastTimeoutId);
  toast.textContent = String(message || '');
  toast.classList.toggle('app-toast--model-switch', variant === 'model-switch');
  toast.hidden = !toast.textContent;
  if (!toast.hidden) {
    appToastTimeoutId = window.setTimeout(() => {
      toast.hidden = true;
      toast.textContent = '';
      toast.classList.remove('app-toast--model-switch');
      appToastTimeoutId = null;
    }, Math.max(1000, Number(durationMs) || 5200));
  }
}

/**
 * Check whether this chat's first retrieval needs a different embedder.
 * The check is read-only and runs before /api/chat starts its blocking load.
 */
async function preflightChatRetrievalEmbedder(operation, chatId) {
  const operationCoordinator = window.operationCoordinator;
  const url = `/api/chat/retrieval-preflight?session_id=${encodeURIComponent(chatId)}`;
  try {
    const {response, stale} = await operationCoordinator.request(
      operation, url, {method: 'POST'}
    );
    if (stale || chatId !== sessionId) return {stale: true, checked: false};
    if (!response.ok) {
      await readApiJson(response, `Request failed (${response.status}).`);
    }
    const result = await readApiJson(response, 'Could not check the chat retrieval embedder.');
    if (result.embedder_load_required) {
      const modelName = String(result.embedder_name || 'selected library embedder').trim();
      showAppToast(
        `Embedder needs to load${modelName ? ` · ${modelName}` : ''}`,
        7000,
        'model-switch',
      );
    }
    return {stale: false, checked: true, noticeShown: Boolean(result.embedder_load_required)};
  } catch (error) {
    // Preflight must not prevent chat generation. The SSE flag remains as a
    // fallback in case the lightweight status request itself failed.
    console.warn('Could not preflight the chat retrieval embedder:', error);
    return {stale: false, checked: false, noticeShown: false};
  }
}

/**
 * Formats a token count for compact display.
 *
 * @param {number} value - Value to format, display, or store.
 * @returns {string} Result of the operation.
 */
function formatTokenCount(value) {
  const count = Math.max(0, Number(value) || 0);
  // Estimates can be fractional; display whole token counts only.
  return Math.floor(count).toLocaleString();
}

/**
 * Updates the context usage, remaining-token count, and generation speed shown in the composer.
 *
 * @param {Object} options - Optional configuration values.
 * @returns {void} No value.
 */
function updateTokenStats({speed, used, left, contextSize, isEstimate = true}) {
  const estimatePrefix = isEstimate ? '~' : '';
  const safeContextSize = Math.max(0, Number(contextSize) || 0);
  const hasContextLeft = left !== null && left !== undefined && Number.isFinite(Number(left));
  const safeLeft = Math.min(
    safeContextSize,
    Math.max(0, Number(left) || 0)
  );
  const percentLeft = safeContextSize > 0
    ? Math.round((safeLeft / safeContextSize) * 100)
    : 0;

  speedStatElement.textContent = speed === null || speed === undefined
    ? 'Speed: — tok/s'
    : `Speed: ${Number(speed).toFixed(2)} tok/s`;
  usedStatElement.textContent =
    `Used: ${estimatePrefix}${formatTokenCount(used)} / ` +
    `${formatTokenCount(safeContextSize)} tokens (${percentLeft}% left)`;

  if (hasContextLeft) updateLowContextNotice(safeLeft, safeContextSize);
}

/**
 * Adds one neutral information entry when a chat falls below the remaining-context threshold.
 * @param {number} contextLeft - Remaining tokens in the active chat context.
 * @param {number} contextSize - Active model context size.
 * @returns {void}
 */
function updateLowContextNotice(contextLeft, contextSize) {
  if (!sessionId || contextSize <= 0) return;
  if (contextNoticeChatId !== sessionId) {
    contextNoticeChatId = sessionId;
    lowContextNoticeActive = false;
  }
  if (contextLeft >= LOW_CONTEXT_NOTICE_THRESHOLD) {
    lowContextNoticeActive = false;
    return;
  }
  if (lowContextNoticeActive) return;
  lowContextNoticeActive = true;
  appendAppLog(
    'CHAT',
    `Context is almost full (${formatTokenCount(contextLeft)} tokens remain). Increase the model context or start a new chat to continue.`,
    false,
    'info',
  );
}

/**
 * Shows or hides the model setup panel and synchronizes its accessibility state.
 *
 * @param {boolean} open - Whether the panel or dialog should be open.
 * @returns {void} No value.
 */
function setSettingsPanelOpen(open) {
  settingsPanelOpen = Boolean(open && selectedModelInfo);
  modelSettingsPanel.hidden = !settingsPanelOpen;
  if (toggleSettingsButton) {
    toggleSettingsButton.hidden = !selectedModelInfo;
    toggleSettingsButton.setAttribute('aria-expanded', String(settingsPanelOpen));
    toggleSettingsButton.textContent = settingsPanelOpen ? 'Hide setup' : 'Model setup';
  }
}

/**
 * Enables or disables model actions according to the current load state.
 *
 * @returns {void} No value.
 */
function updateModelActionButtons() {
  const busy = isGenerating || modelActionPending;
  const transitioning = modelLoadStatus === 'loading' || modelLoadStatus === 'unloading';

  // Selecting a new GGUF replaces the current model on the backend.
  openModelButton.hidden = false;
  openModelButton.disabled = busy || transitioning;
  if (toggleSettingsButton) {
    toggleSettingsButton.hidden = !selectedModelInfo;
    toggleSettingsButton.disabled = !selectedModelInfo;
    toggleSettingsButton.setAttribute('aria-expanded', String(settingsPanelOpen));
    toggleSettingsButton.textContent = settingsPanelOpen ? 'Hide setup' : 'Model setup';
  }
  openModelButton.textContent = modelLoadStatus === 'loading'
    ? 'Loading…'
    : modelLoadStatus === 'unloading'
      ? 'Unloading…'
      : 'Open GGUF…';

  unloadModelButton.hidden = modelLoadStatus !== 'ready';
  unloadModelButton.disabled = busy || modelLoadStatus !== 'ready';
  if (loadSelectedModelButton) {
    loadSelectedModelButton.disabled = !selectedModelPath || busy || transitioning;
    loadSelectedModelButton.textContent = modelReady ? 'RELOAD MODEL' : 'LOAD MODEL';
  }
  if (applySuggestedValuesButton) {
    applySuggestedValuesButton.disabled = (
      !latestModelLoadReport?.recommendation_available || busy || transitioning
    );
  }
}

/**
 * Updates the UI state for an active generation request.
 *
 * @param {number} value - Value to format, display, or store.
 * @returns {void} No value.
 */
function setGenerating(value) {
  isGenerating = value;
  inputElement.disabled = !modelReady || value;
  if (queryExpansionToggle) queryExpansionToggle.disabled = value;
  sendButton.disabled = !modelReady || value;
  sendButton.hidden = value;
  const modelOperation = window.operationCoordinator?.current('model.lifecycle');
  stopButton.hidden = value ? queryGenerationActive : !modelOperation;
  stopButton.disabled = Boolean(modelOperation?.cancelRequested);
  if (!value && modelOperation) {
    stopButton.setAttribute('aria-label', 'Stop model operation');
    stopButton.title = 'Stop GGUF inspection or model lifecycle work';
  } else {
    stopButton.setAttribute('aria-label', 'Stop generation');
    stopButton.title = 'Stop generation';
  }
  if (queryReviewStopButton) queryReviewStopButton.hidden = !value || !queryGenerationActive;
  messagesElement.querySelectorAll('[data-message-action]').forEach(button => {
    const row = button.closest('.message-row');
    button.disabled = value || row?.classList.contains('message-pending');
  });
  if (newChatButton) newChatButton.disabled = value || switchingChat;
  if (newTopicButton) newTopicButton.disabled = value || switchingChat;
  chatTreeElement?.querySelectorAll('button').forEach(button => {
    button.disabled = value || switchingChat;
  });
  chatTreeElement?.querySelectorAll('[data-drag-kind]').forEach(item => {
    item.draggable = !value && !switchingChat;
  });
  if (value) runtimeElement.textContent = 'Preparing request…';
  updateModelActionButtons();
}

/**
 * Synchronizes the reasoning toggle with the current backend setting.
 *
 * @param {boolean} enabled - Whether the feature or control is enabled.
 * @returns {void} No value.
 */
function setThinking(enabled) {
  thinkingEnabled = Boolean(enabled);
  thinkToggle.setAttribute('aria-pressed', String(thinkingEnabled));
  thinkLabel.textContent = thinkingEnabled ? 'ON' : 'OFF';
}

/**
 * Persists a changed reasoning setting through the API.
 *
 * @param {boolean} enabled - Whether the feature or control is enabled.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function updateThinking(enabled) {
  const response = await fetch('/api/think', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({session_id: sessionId, enabled})
  });
  const result = await readApiJson(response, 'Could not change thinking mode.');
  setThinking(result.thinking_enabled);
}

/**
 * Marks a message as pending or complete and updates its available actions.
 *
 * @param {Object} message - Chat message record being processed.
 * @param {boolean} pending - Pending passed to this operation.
 * @returns {void} No value.
 */
function setMessagePending(message, pending) {
  message.pending = pending;
  message.row.classList.toggle('message-pending', pending);
  message.row.querySelectorAll('[data-message-action]').forEach(button => {
    button.disabled = pending || isGenerating;
  });
}

/**
 * Refreshes the message indexes used by chat message controls.
 *
 * @returns {void} No value.
 */
function reindexMessages() {
  [...messagesElement.querySelectorAll('.message-row')].forEach((row, index) => {
    row.dataset.messageIndex = String(index);
    if (row._message) row._message.index = index;
  });
  welcomeElement.hidden = messagesElement.children.length > 0;
}

/**
 * Formats retrieval diagnostics into the status line shown in the chat.
 *
 * @param {Object} diagnostics - Retrieval diagnostic data.
 * @returns {*} Result of the operation.
 */
function formatKnowledgeRetrievalStatus(diagnostics) {
  if (!diagnostics || typeof diagnostics !== 'object') return '';
  const attachment = diagnostics.temporary_attachment;
  const attachmentWarning = attachment && attachment.reranker_state === 'failed_vector_fallback'
    ? ` WARNING: ${attachment.reranker_warning || 'Temporary attachment reranking failed; vector ranking was used.'}`
    : '';
  const withAttachmentWarning = message => `${message}${attachmentWarning}`;
  const state = diagnostics.state || 'unknown';
  if (state === 'disabled') {
    return withAttachmentWarning('Knowledge: disabled for this chat; embedding model and reranker were not run.');
  }
  if (state === 'previous_turn_passages_included') {
    const count = Number(diagnostics.source_count || 0);
    return withAttachmentWarning(String(diagnostics.message || `Knowledge is off; ${count} passage(s) retrieved in earlier turns remain in this conversation. No new search was run.`));
  }
  if (state === 'previous_sources_reused') {
    return withAttachmentWarning(String(diagnostics.message || 'Knowledge: reusing previously retrieved passages; no new search was run.'));
  }
  if (state === 'no_selected_profiles') {
    return withAttachmentWarning('Knowledge: enabled, but no ready document profiles are selected; embedding model and reranker were not run.');
  }
  if (state === 'not_configured') {
    return withAttachmentWarning('Knowledge: retrieval service is unavailable.');
  }

  const profileCount = Number(diagnostics.selected_profile_count || 0);
  const queryCount = Number(diagnostics.embedder_query_count || 0);
  const candidateCount = Number(diagnostics.vector_candidate_count || diagnostics.candidate_count || 0);
  const sourceCount = Number(diagnostics.source_count || 0);
  const rerankerState = diagnostics.reranker_state || 'not_run';
  const queryLabel = `${queryCount} ${queryCount === 1 ? 'query' : 'queries'}`;
  const embedderName = String(diagnostics.embedder_name || 'Embedding model').trim();
  const rerankerText = rerankerState === 'used'
    ? 'reranker used'
    : (rerankerState === 'not_loaded'
      ? 'reranker requested but not loaded; vector ranking used'
      : (rerankerState === 'disabled' ? 'reranker disabled' : 'reranker not run (no candidates)'));
  if (state === 'no_matches') {
    return withAttachmentWarning(`Knowledge: ${embedderName} embedded ${queryLabel}; searched ${profileCount} profile(s), found no passages; ${rerankerText}.`);
  }
  if (state === 'stale_results') {
    return withAttachmentWarning(`Knowledge: searched ${profileCount} profile(s), but their results became unavailable before use.`);
  }
  if (state === 'retrieved') {
    return withAttachmentWarning(`Knowledge: ${embedderName} embedded ${queryLabel}; searched ${profileCount} profile(s), ${candidateCount} candidates; ${rerankerText}; ${sourceCount} snippet(s) attached.`);
  }
  return withAttachmentWarning(String(diagnostics.message || 'Knowledge retrieval did not run.'));
}

/**
 * Consumes streamed generation events and updates the assistant message.
 *
 * @param {Response} response - HTTP response returned by the backend.
 * @param {HTMLElement} assistantMessage - Assistant message element receiving streamed content.
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function consumeGenerationStream(
  response,
  assistantMessage,
  {operation = null, chatId = sessionId, embedderNoticeShown = false} = {}
) {
  const operationCoordinator = window.operationCoordinator;
  // A Stop request marks operation.cancelRequested immediately, which makes
  // operationCoordinator.isCurrent() return false. Keep this stream attached
  // to its owner until the backend sends the terminal `stopped` event so the
  // partial answer and its token/context statistics are not discarded.
  const isCurrent = () => (
    sessionId === chatId
    && (!operation || (
      !operation.stale
      && !operation.controller?.signal?.aborted
      && operationCoordinator?.current(operation.scope) === operation
    ))
  );
  if (!isCurrent()) {
    if (operation) await operationCoordinator.cancel(operation);
    return {stale: true, text: ''};
  }
  if (!response.ok) {
    await readApiJson(response, `Request failed (${response.status}).`);
  }
  if (!response.body) throw new Error('The browser does not support streamed responses.');

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let responseText = '';
  let knowledgeStatusText = '';
  let terminalEventReceived = false;

  try {
    while (true) {
      if (!isCurrent()) {
        if (operation && !operation.cancelRequested) {
          await operationCoordinator.cancel(operation);
        }
        return {stale: true, text: responseText};
      }

      let readResult;
      try {
        readResult = await reader.read();
      } catch (error) {
        if (error?.name === 'AbortError' && operation?.cancelRequested) {
          return {cancelled: true, text: responseText};
        }
        throw error;
      }
      const {value, done} = readResult;
      if (done) break;
      buffer += decoder.decode(value, {stream: true});

      let boundary;
      while ((boundary = buffer.indexOf('\n\n')) !== -1) {
        const rawEvent = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const data = rawEvent.split('\n')
          .filter(line => line.startsWith('data:'))
          .map(line => line.slice(5).trim())
          .join('\n');
        if (!data) continue;
        if (!isCurrent()) {
          if (operation && !operation.cancelRequested) {
            await operationCoordinator.cancel(operation);
          }
          return {stale: true, text: responseText};
        }

        const event = JSON.parse(data);
        if (event.type === 'start') {
          if (event.embedder_load_required && !embedderNoticeShown) {
            showAppToast('Embedder needs to load for this retrieval context.', 7000, 'model-switch');
          }
          setMessageSources(assistantMessage, event.sources || [], event.source_info || event.knowledge || null);
          setMessagePlagiarismFindings(assistantMessage, event.plagiarism || null);
          showMessageThinkingPlaceholder(assistantMessage, Boolean(event.thinking_enabled));
          knowledgeStatusText = formatKnowledgeRetrievalStatus(event.knowledge);
          lastKnowledgeRetrievalStatus = knowledgeStatusText;
          runtimeElement.textContent = knowledgeStatusText
            ? `${knowledgeStatusText} Generating…`
            : 'Generating…';
        } else if (event.type === 'thinking') {
          assistantMessage.thinkingText += event.text;
          updateMessageThinking(assistantMessage, assistantMessage.thinkingText, false);
        } else if (event.type === 'delta') {
          responseText += event.text;
          assistantMessage.text = responseText;
          updateMessage(assistantMessage, false);
        } else if (event.type === 'done' || event.type === 'stopped') {
          terminalEventReceived = true;
          assistantMessage.text = responseText;
          setMessagePending(assistantMessage, false);
          if (event.type === 'stopped' && !responseText && !assistantMessage.thinkingText) {
            assistantMessage.row.remove();
            reindexMessages();
          } else {
            updateMessageThinking(assistantMessage, assistantMessage.thinkingText, true);
            updateMessage(assistantMessage, true);
          }
          const messageStats = {
            speed_tokens_per_second: event.speed_tokens_per_second,
            context_used: event.context_used,
            context_left: event.context_left,
            context_size: event.context_size,
            context_is_estimate: event.context_is_estimate ?? event.context_prompt_is_estimate,
            generation_seconds: event.generation_seconds
          };
          setMessageStats(assistantMessage, messageStats);
          updateTokenStats({
            speed: event.speed_tokens_per_second,
            used: event.context_used,
            left: event.context_left,
            contextSize: event.context_size,
            isEstimate: event.context_is_estimate ?? event.context_prompt_is_estimate
          });
          runtimeElement.textContent = event.type === 'stopped'
            ? 'Generation stopped. Model remains loaded.'
            : knowledgeStatusText;
        } else if (event.type === 'think') {
          terminalEventReceived = true;
          setThinking(event.thinking_enabled);
          assistantMessage.text = `Thinking ${event.thinking_enabled ? 'enabled' : 'disabled'}.`;
          setMessagePending(assistantMessage, false);
          updateMessage(assistantMessage, true);
        } else if (event.type === 'error') {
          throw new Error(event.message || 'Generation failed.');
        }
      }
    }
  } finally {
    try { reader.releaseLock(); } catch (_) { /* stream may already be detached */ }
  }

  if (!isCurrent()) return {stale: true, text: responseText};
  if (!terminalEventReceived && !operation?.cancelRequested) {
    throw new Error('The generation stream ended before a completion event was received.');
  }
  setMessagePending(assistantMessage, false);
  return {text: responseText, stopped: Boolean(operation?.cancelRequested)};
}

/**
 * Refreshes model context usage displayed by the chat interface.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function refreshContextStats() {
  try {
    const response = await fetchWithTimeout(
      `/api/status?session_id=${encodeURIComponent(sessionId)}`
    );
    if (!response.ok) return;
    const status = await response.json();
    updateTokenStats({
      speed: status.speed_tokens_per_second,
      used: status.context_used,
      left: status.context_left,
      contextSize: status.context_size,
      isEstimate: status.context_is_estimate
    });
  } catch (_) {
    // The history mutation succeeded; a temporary status refresh failure is harmless.
  }
}

/**
 * Updates the three-question helper text from the active Knowledge state.
 *
 * @param {Object|null} [status] - Latest Knowledge status returned by the API.
 * @returns {void} No value.
 */
function updateQueryExpansionHint(status = null) {
  const hint = document.getElementById('query-expansion-hint');
  if (!hint) return;
  const knowledgeEnabled = Boolean(document.getElementById('chat-use-knowledge')?.checked);
  if (!knowledgeEnabled) {
    hint.textContent = 'Turn Knowledge ON to generate search questions.';
    return;
  }
  if (typeof modelReady !== 'undefined' && !modelReady) {
    hint.textContent = 'Load a chat model before generating search questions.';
    return;
  }
  const currentStatus = status || window.latestKnowledgeStatus || {};
  const libraryId = knowledgeChatState?.library_id || document.getElementById('knowledge-library-select')?.value || '';
  const library = (currentStatus.libraries || knowledgeLibraries || []).find(item => item.id === libraryId);
  if (!library || !library.embedder_id) {
    hint.textContent = 'Select a library with a registered embedder.';
    return;
  }
  if (!currentStatus.embedder_loaded
      || currentStatus.active_embedder_id !== library.embedder_id
      || currentStatus.active_library_id !== library.id) {
    hint.textContent = `Requires ${library.embedder_name || 'this library’s embedder'} loaded for the selected library.`;
    return;
  }
  const treeMatchesLibrary = knowledgeTree?.library?.id === library.id;
  const selectedReadyProfiles = treeMatchesLibrary && typeof buildKnowledgeSelectionIndex === 'function'
    ? [...buildKnowledgeSelectionIndex(knowledgeTree).entries.values()]
      .filter(entry => entry.selected && entry.profile).length
    : 0;
  if (!treeMatchesLibrary || selectedReadyProfiles < 1) {
    hint.textContent = `Embedder ready · select at least one indexed document in ${library.name || 'this library'}.`;
    return;
  }
  hint.textContent = `Ready · ${library.embedder_name || 'Library embedder'} loaded · ${selectedReadyProfiles} indexed profile(s) selected.`;
}

/**
 * Validates and routes a new user message into the chat workflow.
 *
 * @param {string} rawMessage - Latest user message text submitted for generation.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function sendMessage(rawMessage) {
  const messageText = rawMessage.trim();
  if (!messageText || isGenerating || !modelReady) return;

  const command = messageText.toLowerCase();
  if (command === '/think on' || command === '/think off' || command === '/think') {
    inputElement.value = '';
    resizeInput();
    try {
      await updateThinking(command === '/think' ? !thinkingEnabled : command === '/think on');
      runtimeElement.textContent = `Thinking ${thinkingEnabled ? 'enabled' : 'disabled'}.`;
    } catch (error) {
      inputElement.value = messageText;
      runtimeElement.textContent = error.message || String(error);
    }
    inputElement.focus();
    return;
  }

  if (queryExpansionToggle?.checked) {
    const knowledgeEnabled = document.getElementById('chat-use-knowledge')?.checked;
    if (!knowledgeEnabled) {
      runtimeElement.textContent = 'Turn Knowledge on in the left sidebar before using generated search questions.';
      return;
    }
    pendingQueryExpansion = {message: messageText, queries: []};
    queryReviewRequestInput.value = messageText;
    openQueryReviewDialog();
    await generateQuerySuggestions(false);
    return;
  }

  await submitChatMessage(messageText, null);
}

/**
 * Submits a user message and starts the corresponding generation request.
 *
 * @param {string} messageText - User message text submitted for generation.
 * @param {string[]} knowledgeQueries - Internal document-search questions; these are not chat messages.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function submitChatMessage(messageText, knowledgeQueries) {
  const targetChatId = sessionId;
  const userMessage = addMessage('user', messageText);
  const assistantMessage = addMessage(
    'assistant', '', userMessage.index + 1, {pending: true}
  );
  const operationCoordinator = window.operationCoordinator;
  let operation = null;
  let outcome = 'completed';
  let operationMessage = '';
  let streamStarted = false;
  inputElement.value = '';
  resizeInput();
  setGenerating(true);

  try {
    operation = await operationCoordinator.start('chat.generate', {
      scope: CHAT_OPERATION_SCOPE,
    });
    if (targetChatId !== sessionId || !operationCoordinator.isCurrent(operation)) {
      await operationCoordinator.cancel(operation);
      return;
    }

    await persistSystemPrompt();
    // Checkbox/profile changes save asynchronously. Flush the latest snapshot
    // before posting /api/chat so retrieval cannot read the previous selection.
    await saveKnowledgeChatSettings({strict: true});
    if (operation.cancelRequested || targetChatId !== sessionId) {
      throw new DOMException('The operation was cancelled.', 'AbortError');
    }
    const embedderPreflight = await preflightChatRetrievalEmbedder(operation, targetChatId);
    if (embedderPreflight.stale || operation.cancelRequested || targetChatId !== sessionId) {
      throw new DOMException('The operation was cancelled.', 'AbortError');
    }

    const payload = {session_id: targetChatId, message: messageText};
    if (Array.isArray(knowledgeQueries) && knowledgeQueries.length) {
      payload.knowledge_queries = knowledgeQueries;
    }
    const {response, stale} = await operationCoordinator.request(
      operation,
      '/api/chat',
      {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      },
    );
    if (stale || targetChatId !== sessionId) {
      await operationCoordinator.cancel(operation);
      return;
    }
    streamStarted = response.ok;
    const streamResult = await consumeGenerationStream(response, assistantMessage, {
      operation,
      chatId: targetChatId,
      embedderNoticeShown: embedderPreflight.noticeShown,
    });
    if (streamResult?.stale) return;
  } catch (error) {
    if (operation?.cancelRequested || error?.name === 'AbortError') {
      if (targetChatId === sessionId) {
        if (!streamStarted) {
          assistantMessage.row.remove();
          userMessage.row.remove();
          reindexMessages();
        }
        runtimeElement.textContent = 'Generation stopped.';
      }
    } else {
      outcome = 'failed';
      operationMessage = error?.message || String(error);
      if (typeof isContextLimitInfoMessage === 'function'
          && isContextLimitInfoMessage(operationMessage)) {
        appendAppLog(
          'CHAT',
          'The model context limit has been reached. Increase the model context or start a new chat, then resend your message.',
          false,
          'info',
        );
      }
      if (targetChatId === sessionId) {
        assistantMessage.row.remove();
        userMessage.row.remove();
        reindexMessages();
        inputElement.value = messageText;
        resizeInput();
        runtimeElement.textContent = operationMessage;
        if ((operationMessage.includes('CHAT_ATTACHMENT_CONTEXT_OVERFLOW:')
              || operationMessage.includes('CHAT_ATTACHMENT_PENDING:'))
            && typeof refreshChatAttachment === 'function') {
          await refreshChatAttachment();
          const budget = await getChatAttachmentContextBudget().catch(() => ({}));
          showChatAttachmentDecision(
            currentChatAttachment,
            {available_context_tokens: budget.context_left, required_context_tokens: currentChatAttachment?.required_context_tokens},
            {
              overflow: operationMessage.includes('CHAT_ATTACHMENT_CONTEXT_OVERFLOW:'),
              pending: operationMessage.includes('CHAT_ATTACHMENT_PENDING:'),
            },
          );
        }
      }
    }
  } finally {
    if (operation) {
      try {
        await operationCoordinator.finish(operation, outcome, operationMessage);
      } catch (error) {
        console.error('Could not finalize chat operation:', error);
      }
    }
    if (targetChatId === sessionId) {
      setMessagePending(assistantMessage, false);
      setGenerating(false);
      await refreshChatLibrary().catch(() => {});
      inputElement.focus();
    } else if (!streamStarted) {
      // A stale pre-dispatch request never reached the backend and has no
      // corresponding persisted messages to restore in the old chat view.
      assistantMessage.row.remove();
      userMessage.row.remove();
    }
  }
}

/**
 * Updates the disabled/loading state of the three-query review dialog.
 *
 * @param {boolean} busy - Busy passed to this operation.
 * @returns {void} No value.
 */
function setQueryReviewBusy(busy) {
  if (queryReviewRetryButton) queryReviewRetryButton.disabled = busy;
  if (queryReviewSubmitButton) queryReviewSubmitButton.disabled = busy || !queryReviewList?.querySelector('textarea');
  if (queryReviewCancelButton) queryReviewCancelButton.disabled = busy;
  if (queryReviewRequestInput) queryReviewRequestInput.disabled = busy;
  if (queryReviewStopButton) {
    queryReviewStopButton.hidden = !busy || !queryGenerationActive;
    queryReviewStopButton.disabled = false;
  }
  queryReviewList?.querySelectorAll('textarea, button').forEach(element => {
    element.disabled = busy;
  });
}

/**
 * Opens the review dialog for generated document-search questions.
 *
 * @returns {void} No value.
 */
function openQueryReviewDialog() {
  if (!queryReviewDialog.open) queryReviewDialog.showModal();
}

/**
 * Refreshes the original user request displayed in the query review dialog.
 *
 * @returns {void} No value.
 */
function updateQueryReviewOriginal() {
  if (pendingQueryExpansion) {
    pendingQueryExpansion.message = queryReviewRequestInput.value.trim();
  }
  const hasRequest = Boolean(queryReviewRequestInput.value.trim());
  queryReviewRetryButton.disabled = isGenerating || !hasRequest;
  queryReviewRetryButton.textContent = pendingQueryExpansion?.queries?.length
    ? 'Generate 3 new questions'
    : 'Generate 3 questions';
}

/**
 * Renders the generated search questions as editable review rows.
 *
 * @param {Array<*>} queries - Queries passed to this operation.
 * @returns {void} No value.
 */
function renderQueryReview(queries) {
  queryReviewList.replaceChildren();
  queryReviewOriginal.textContent = `Original request: ${pendingQueryExpansion.message}`;
  queries.forEach((query, index) => {
    const row = document.createElement('div');
    row.className = 'query-review-row';

    const heading = document.createElement('div');
    heading.className = 'query-review-row-heading';
    const label = document.createElement('strong');
    label.textContent = `Search question ${index + 1}`;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'secondary-button query-review-remove';
    remove.textContent = 'Delete';
    remove.dataset.queryReviewDelete = 'true';
    heading.append(label, remove);

    const textarea = document.createElement('textarea');
    textarea.rows = 2;
    textarea.value = query;
    textarea.maxLength = 4000;
    textarea.setAttribute('aria-label', `Edit search question ${index + 1}`);
    row.append(heading, textarea);
    queryReviewList.appendChild(row);
  });
  queryReviewSubmitButton.disabled = queries.length === 0;
}

/**
 * Generates three internal document-search questions for the current request.
 *
 * @param {boolean} isRetry - Whether this is a retry of query generation.
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function generateQuerySuggestions(isRetry) {
  if (isGenerating) return;
  const requestText = queryReviewRequestInput?.value.trim() || pendingQueryExpansion?.message || '';
  if (!requestText) {
    openQueryReviewDialog();
    queryReviewStatus.textContent = 'Enter your original request above, then generate the three search questions.';
    updateQueryReviewOriginal();
    queryReviewRequestInput?.focus();
    return;
  }

  const targetChatId = sessionId;
  const operationCoordinator = window.operationCoordinator;
  let operation = null;
  let outcome = 'completed';
  let operationMessage = '';
  pendingQueryExpansion = {message: requestText, queries: []};
  queryReviewRequestInput.value = requestText;
  openQueryReviewDialog();
  queryGenerationActive = true;
  setGenerating(true);
  setQueryReviewBusy(true);
  queryReviewStatus.textContent = isRetry
    ? 'Generating three new questions…'
    : 'Generating three search questions…';
  runtimeElement.textContent = 'Generating search questions…';

  try {
    operation = await operationCoordinator.start('chat.query_suggestions', {
      scope: CHAT_OPERATION_SCOPE,
    });
    if (targetChatId !== sessionId || !operationCoordinator.isCurrent(operation)) {
      await operationCoordinator.cancel(operation);
      return;
    }

    const {response, stale} = await operationCoordinator.request(
      operation,
      '/api/chat/query-suggestions',
      {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({session_id: targetChatId, message: requestText}),
      },
    );
    if (stale || targetChatId !== sessionId) return;
    const result = await readApiJson(response, 'Could not generate search questions.');
    if (
      operation.cancelRequested
      || targetChatId !== sessionId
      || !operationCoordinator.isCurrent(operation)
    ) return;

    const queries = Array.isArray(result.queries)
      ? result.queries.map(item => String(item || '').trim()).filter(Boolean)
      : [];
    if (queries.length !== 3) throw new Error('The model did not return exactly three questions. Try again.');

    pendingQueryExpansion.queries = queries;
    renderQueryReview(queries);
    queryReviewStatus.textContent = 'Edit or delete questions, or generate a new set. Nothing is searched until you choose Search and send.';
    queryReviewRetryButton.textContent = 'Generate 3 new questions';
    runtimeElement.textContent = 'Review the three generated search questions.';
  } catch (error) {
    if (operation?.cancelRequested || error?.name === 'AbortError') {
      if (targetChatId === sessionId && queryReviewDialog.open) {
        queryReviewStatus.textContent = 'Question generation stopped. You can retry or edit the original request.';
        runtimeElement.textContent = 'Question generation stopped.';
      }
    } else {
      outcome = 'failed';
      operationMessage = error?.message || String(error);
      if (targetChatId === sessionId && queryReviewDialog.open) {
        queryReviewStatus.textContent = operationMessage;
        runtimeElement.textContent = operationMessage;
        queryReviewSubmitButton.disabled = true;
      }
    }
  } finally {
    if (operation) {
      try {
        await operationCoordinator.finish(operation, outcome, operationMessage);
      } catch (error) {
        console.error('Could not finalize query-generation operation:', error);
      }
    }
    if (targetChatId === sessionId) {
      queryGenerationActive = false;
      setGenerating(false);
      setQueryReviewBusy(false);
      queryReviewStopButton.hidden = true;
      updateQueryReviewOriginal();
      if (!queryReviewList.children.length) queryReviewSubmitButton.disabled = true;
    }
  }
}

/**
 * Cancels the pending query review and stops its active request when necessary.
 *
 * @returns {void} No value.
 */
function cancelQueryReview() {
  pendingQueryExpansion = null;
  if (isGenerating && queryGenerationActive) {
    requestGenerationStop(queryReviewStopButton).catch(() => {});
  }
  if (queryReviewDialog.open) queryReviewDialog.close();
  queryReviewList.replaceChildren();
  queryReviewRequestInput.value = '';
  queryReviewStatus.textContent = '';
  queryExpansionToggle.checked = false;
  inputElement.focus();
}

/**
 * Submits the reviewed internal search questions for retrieval.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function submitReviewedQueries() {
  if (!pendingQueryExpansion || isGenerating) return;
  const queries = [...queryReviewList.querySelectorAll('textarea')]
    .map(item => item.value.trim()).filter(Boolean);
  if (!queries.length) {
    queryReviewStatus.textContent = 'Keep at least one non-empty search question, or cancel.';
    return;
  }
  if (queries.length > 3) {
    queryReviewStatus.textContent = 'At most three search questions can be submitted.';
    return;
  }
  const message = queryReviewRequestInput.value.trim() || pendingQueryExpansion.message;
  if (!message) {
    queryReviewStatus.textContent = 'Enter your original request before searching.';
    return;
  }
  pendingQueryExpansion = null;
  if (queryReviewDialog.open) queryReviewDialog.close();
  queryReviewList.replaceChildren();
  queryReviewRequestInput.value = '';
  queryReviewStatus.textContent = '';
  queryExpansionToggle.checked = false;
  await submitChatMessage(message, queries);
}

queryReviewList?.addEventListener('click', event => {
  const remove = event.target.closest('[data-query-review-delete]');
  if (!remove || isGenerating) return;
  remove.closest('.query-review-row')?.remove();
  const rows = [...queryReviewList.querySelectorAll('.query-review-row')];
  rows.forEach((row, index) => {
    const label = row.querySelector('strong');
    if (label) label.textContent = `Search question ${index + 1}`;
    row.querySelector('textarea')?.setAttribute('aria-label', `Edit search question ${index + 1}`);
  });
  queryReviewSubmitButton.disabled = rows.length === 0;
});
queryReviewRetryButton?.addEventListener('click', () => generateQuerySuggestions(Boolean(pendingQueryExpansion?.queries?.length)));
queryReviewStopButton?.addEventListener('click', () => requestGenerationStop(queryReviewStopButton));
queryReviewRequestInput?.addEventListener('input', updateQueryReviewOriginal);
queryReviewSubmitButton?.addEventListener('click', () => submitReviewedQueries());
queryReviewCancelButton?.addEventListener('click', () => cancelQueryReview());
queryReviewDialog?.addEventListener('cancel', () => {
  if (isGenerating && queryGenerationActive) {
    requestGenerationStop(queryReviewStopButton).catch(() => {});
  }
  pendingQueryExpansion = null;
  queryReviewRequestInput.value = '';
  queryReviewList.replaceChildren();
  queryExpansionToggle.checked = false;
});

/**
 * Finds the user message associated with a selected assistant message.
 *
 * @param {Object} message - Chat message record being processed.
 * @returns {*} Result of the operation.
 */
function findPreviousUserMessage(message) {
  let row = message.row.previousElementSibling;
  while (row) {
    if (row._message?.role === 'user') return row._message;
    row = row.previousElementSibling;
  }
  return null;
}

/**
 * Repeats generation for the user message associated with an assistant answer.
 *
 * @param {Object} message - Chat message record being processed.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function repeatAssistantMessage(message) {
  if (message.role !== 'assistant' || message.pending || isGenerating) return;
  const previousUserMessage = findPreviousUserMessage(message);
  if (!previousUserMessage) {
    runtimeElement.textContent = 'Cannot repeat this response: its preceding user message was not found.';
    return;
  }
  await sendMessageFromBubble(previousUserMessage, previousUserMessage.text);
}

/**
 * Persists an edited user message before regenerating its response.
 *
 * @param {Object} message - Chat message record being processed.
 * @param {string} content - Content passed to this operation.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function saveEditedMessage(message, content) {
  const response = await fetch('/api/messages/edit', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      session_id: sessionId,
      index: message.index,
      content
    })
  });
  const result = await readApiJson(response, 'Could not edit message.');

  message.text = result.content;
  message.role = result.role;
  message.row.classList.toggle('user', result.role === 'user');
  message.row.classList.toggle('assistant', result.role === 'assistant');
  message.row.querySelector('.message-label').textContent =
    result.role === 'user' ? 'You' : 'Assistant';
  const repeatButton = message.row.querySelector('[data-message-action="repeat"]');
  if (repeatButton) repeatButton.hidden = result.role !== 'assistant';
  message.row.querySelector('.message-editor')?.remove();
  message.content.hidden = false;
  updateMessage(message, true);
  await refreshContextStats();
  await refreshChatLibrary();
}

/**
 * Replaces a message bubble with its inline editor.
 *
 * @param {Object} message - Chat message record being processed.
 * @returns {void} No value.
 */
function openMessageEditor(message) {
  if (message.pending || isGenerating || message.row.querySelector('.message-editor')) return;
  message.content.hidden = true;

  const editor = document.createElement('div');
  editor.className = 'message-editor';
  const textarea = document.createElement('textarea');
  textarea.value = message.text;
  textarea.rows = Math.min(12, Math.max(3, message.text.split('\n').length + 1));
  textarea.setAttribute('aria-label', 'Edit message');

  const controls = document.createElement('div');
  controls.className = 'message-editor-actions';
  const saveButton = document.createElement('button');
  saveButton.type = 'button';
  saveButton.className = 'secondary-button';
  saveButton.textContent = 'Save';
  const sendEditedButton = document.createElement('button');
  sendEditedButton.type = 'button';
  sendEditedButton.className = 'message-send-edited';
  sendEditedButton.textContent = 'Send edited';
  const cancelButton = document.createElement('button');
  cancelButton.type = 'button';
  cancelButton.className = 'secondary-button';
  cancelButton.textContent = 'Cancel';
  controls.append(saveButton, sendEditedButton, cancelButton);
  editor.append(textarea, controls);
  message.row.appendChild(editor);
  textarea.focus();

  saveButton.addEventListener('click', async () => {
    saveButton.disabled = true;
    try {
      const content = textarea.value;
      await saveEditedMessage(message, content);
    } catch (error) {
      runtimeElement.textContent = error.message || String(error);
      saveButton.disabled = false;
    }
  });
  sendEditedButton.addEventListener('click', () => {
    sendMessageFromBubble(message, textarea.value);
  });
  cancelButton.addEventListener('click', () => {
    editor.remove();
    message.content.hidden = false;
  });
}

/**
 * Deletes a message and updates the active conversation.
 *
 * @param {Object} message - Chat message record being processed.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function deleteMessage(message) {
  if (isGenerating || message.pending) return;
  const roleLabel = message.role === 'user' ? 'user message' : 'assistant response';
  const preview = String(message.text || '').trim().replace(/\s+/g, ' ').slice(0, 100);
  const detail = preview ? `\n\n“${preview}${message.text.length > 100 ? '…' : ''}”` : '';
  if (!window.confirm(`Delete this ${roleLabel}? This removes only this message from the conversation.${detail}`)) return;
  const response = await fetch('/api/messages/delete', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({session_id: sessionId, index: message.index})
  });
  const result = await readApiJson(response, 'Could not delete message.');

  message.row.remove();
  reindexMessages();
  await refreshContextStats();
  await refreshChatLibrary();
  runtimeElement.textContent = 'Message deleted. Other messages were left unchanged.';
}

/**
 * Resends an existing or edited user message from its message controls.
 *
 * @param {Object} message - Chat message record being processed.
 * @param {string} [editedContent] - Edited user message text to submit.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function sendMessageFromBubble(message, editedContent = message.text) {
  const content = editedContent.trim();
  if (!content || isGenerating || !modelReady || message.pending) return;

  const targetChatId = sessionId;
  const operationCoordinator = window.operationCoordinator;
  let operation = null;
  let outcome = 'completed';
  let operationMessage = '';
  let branchApplied = false;
  let assistantMessage = null;
  setGenerating(true);
  runtimeElement.textContent = 'Starting new branch…';

  try {
    operation = await operationCoordinator.start('chat.generate', {
      scope: CHAT_OPERATION_SCOPE,
    });
    if (targetChatId !== sessionId || !operationCoordinator.isCurrent(operation)) {
      await operationCoordinator.cancel(operation);
      return;
    }

    await persistSystemPrompt();
    await saveKnowledgeChatSettings({strict: true});
    if (operation.cancelRequested || targetChatId !== sessionId) {
      throw new DOMException('The operation was cancelled.', 'AbortError');
    }
    const embedderPreflight = await preflightChatRetrievalEmbedder(operation, targetChatId);
    if (embedderPreflight.stale || operation.cancelRequested || targetChatId !== sessionId) {
      throw new DOMException('The operation was cancelled.', 'AbortError');
    }
    const {response, stale} = await operationCoordinator.request(
      operation,
      '/api/messages/send',
      {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({session_id: targetChatId, index: message.index, content}),
      },
    );
    if (stale || targetChatId !== sessionId) {
      await operationCoordinator.cancel(operation);
      return;
    }
    if (!response.ok) {
      await readApiJson(response, `Request failed (${response.status}).`);
    }

    branchApplied = true;
    let next = message.row.nextElementSibling;
    while (next) {
      const current = next;
      next = next.nextElementSibling;
      current.remove();
    }

    message.text = content;
    message.role = 'user';
    message.row.classList.remove('assistant');
    message.row.classList.add('user');
    if (message.statsElement) message.statsElement.hidden = true;
    message.row.querySelector('.message-label').textContent = 'You';
    syncMessageActionVisibility(message);
    message.row.querySelector('.message-editor')?.remove();
    message.content.hidden = false;
    updateMessage(message, true);
    reindexMessages();

    assistantMessage = addMessage(
      'assistant', '', message.index + 1, {pending: true}
    );
    await consumeGenerationStream(response, assistantMessage, {
      operation,
      chatId: targetChatId,
      embedderNoticeShown: embedderPreflight.noticeShown,
    });
  } catch (error) {
    if (assistantMessage) assistantMessage.row.remove();
    if (branchApplied) {
      message.text = content;
      message.role = 'user';
      message.row.classList.remove('assistant');
      message.row.classList.add('user');
      if (message.statsElement) message.statsElement.hidden = true;
      message.row.querySelector('.message-label').textContent = 'You';
      syncMessageActionVisibility(message);
      message.row.querySelector('.message-editor')?.remove();
      message.content.hidden = false;
      updateMessage(message, true);
      reindexMessages();
    }
    if (targetChatId === sessionId) {
      if (operation?.cancelRequested || error?.name === 'AbortError') {
        runtimeElement.textContent = 'Generation stopped.';
      } else {
        outcome = 'failed';
        operationMessage = error?.message || String(error);
        runtimeElement.textContent = operationMessage;
      }
    }
  } finally {
    if (operation) {
      try {
        await operationCoordinator.finish(operation, outcome, operationMessage);
      } catch (error) {
        console.error('Could not finalize chat operation:', error);
      }
    }
    if (targetChatId === sessionId) {
      if (assistantMessage) setMessagePending(assistantMessage, false);
      setGenerating(false);
      await refreshContextStats();
      await refreshChatLibrary().catch(() => {});
      inputElement.focus();
    }
  }
}

/**
 * Requests cancellation of the active generation or query-generation operation.
 *
 * @param {HTMLElement} [button] - Button element receiving the action or feedback.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function requestGenerationStop(button = stopButton) {
  if (!isGenerating) {
    const modelOperation = window.operationCoordinator?.current('model.lifecycle');
    if (!modelOperation || modelOperation.cancelRequested) return;
    if (button) button.disabled = true;
    runtimeElement.textContent = 'Stopping model operation…';
    try {
      // Do not abort the model request: the backend must reach its safe
      // cancellation point and report whether native cleanup is still pending.
      const state = await window.operationCoordinator.cancel(modelOperation, {
        abortRequest: false,
      });
      if (state?.cancel_requested) {
        runtimeElement.textContent = state.phase === 'constructing_native_model'
          ? 'Stop requested. llama.cpp initialization cannot be interrupted; the new model will be closed before activation.'
          : 'Stop requested. The model operation will stop at its next safe checkpoint.';
      } else if (state?.cancellable === false) {
        runtimeElement.textContent = state.message
          || 'Native model cleanup has started and must finish safely.';
        if (button) button.disabled = true;
      }
    } catch (error) {
      if (button) button.disabled = false;
      runtimeElement.textContent = error.message || String(error);
    }
    return;
  }

  const operation = window.operationCoordinator?.current(CHAT_OPERATION_SCOPE);
  if (!operation || operation.cancelRequested) return;
  if (button) button.disabled = true;
  if (queryGenerationActive && queryReviewDialog.open) {
    queryReviewStatus.textContent = 'Stopping question generation…';
  }
  runtimeElement.textContent = 'Stopping request…';
  try {
    // Keep an active chat stream open so the backend can return its final
    // partial response and token/context metrics. Query generation is a
    // non-streaming request and resolves with a cancellation response.
    await window.operationCoordinator.cancel(operation, {abortRequest: false});
    if (!operation.dispatched) {
      runtimeElement.textContent = 'Request stopped before dispatch.';
    } else if (!queryGenerationActive) {
      runtimeElement.textContent =
        'Stop requested. The current retrieval or generation step will stop safely; the model stays loaded.';
    }
  } catch (error) {
    if (button) button.disabled = false;
    runtimeElement.textContent = error.message || String(error);
  }
}

/**
 * Stops the current generation operation.
 *
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function stopGeneration() {
  return requestGenerationStop(stopButton);
}

messagesElement.addEventListener('click', async event => {
  const button = event.target.closest('[data-message-action]');
  if (!button) return;
  const row = button.closest('.message-row');
  const message = row?._message;
  if (!message || message.pending || isGenerating) return;

  const action = button.dataset.messageAction;
  try {
    if (action === 'copy') {
      await navigator.clipboard.writeText(message.text);
      runtimeElement.textContent = 'Message copied.';
    } else if (action === 'edit') {
      openMessageEditor(message);
    } else if (action === 'delete') {
      await deleteMessage(message);
    } else if (action === 'send') {
      await sendMessageFromBubble(message);
    } else if (action === 'repeat') {
      await repeatAssistantMessage(message);
    } else if (action === 'sources') {
      showMessageSources(message);
    }
  } catch (error) {
    runtimeElement.textContent = error.message || String(error);
  }
});

/**
 * Adjusts the message composer height to fit its current text.
 *
 * @returns {void} No value.
 */
function resizeInput() {
  inputElement.style.height = 'auto';
  inputElement.style.height = `${Math.min(inputElement.scrollHeight, 190)}px`;
}

/**
 * Waits for the specified duration.
 *
 * @param {number} milliseconds - Delay duration in milliseconds.
 * @returns {*} Result of the operation.
 */
function delay(milliseconds) {
  return new Promise(resolve => window.setTimeout(resolve, milliseconds));
}

/**
 * Formats knowledge duration.
 *
 * @param {number} value - Value to format, display, or store.
 * @returns {*} Result of the operation.
 */
function formatKnowledgeDuration(value) {
  const seconds = Math.max(0, Math.round(Number(value) || 0));
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  const remainder = seconds % 60;
  if (minutes < 60) return `${minutes}m ${remainder}s`;
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
}

/**
 * Performs a fetch request with a bounded timeout and abort signal.
 *
 * @param {string} url - Url passed to this operation.
 * @param {number} [timeoutMs] - Maximum request duration in milliseconds.
 * @param {Object} [options] - Optional configuration values.
 * @returns {Promise<Response>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function fetchWithTimeout(
  url,
  timeoutMs = STATUS_REQUEST_TIMEOUT_MS,
  options = {}
) {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...options,
      cache: 'no-store',
      signal: controller.signal
    });
  } finally {
    window.clearTimeout(timeoutId);
  }
}

/**
 * Updates the model readiness state and related interface controls.
 *
 * @param {string} status - Current model or operation status.
 * @returns {void} No value.
 */
function setModelStatus(status) {
  modelLoadStatus = status || 'unloaded';
  modelReady = modelLoadStatus === 'ready';
  inputElement.disabled = !modelReady || isGenerating;
  sendButton.disabled = !modelReady || isGenerating;
  document.querySelectorAll('.suggestion').forEach(button => {
    button.disabled = !modelReady;
  });
  updateModelActionButtons();
}

