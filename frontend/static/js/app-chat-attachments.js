/**
 * @fileoverview Chat-owned, temporary PDF/TXT attachment workflow.
 *
 * Attachments never enter the permanent Knowledge Library. One document is
 * associated with the active chat; the backend owns parsing, context checks,
 * isolated indexing, and deletion cleanup.
 */
'use strict';

const chatAttachmentsElement = document.getElementById('chat-attachments');
const chatAttachmentDecisionDialog = document.getElementById('chat-attachment-decision');
const chatAttachmentDecisionDetails = document.getElementById('chat-attachment-decision-details');
const chatAttachmentDecisionTitle = document.getElementById('chat-attachment-dialog-title');
const chatAttachmentOpenSettingsButton = document.getElementById('chat-attachment-open-settings');
const chatAttachmentEmbedButton = document.getElementById('chat-attachment-embed');
const chatAttachmentCancelButton = document.getElementById('chat-attachment-cancel');
const chatAttachmentDropHint = document.getElementById('chat-attachment-drop-hint');
const composerWrapElement = document.querySelector('.composer-wrap');
let currentChatAttachment = null;
let currentChatAttachmentOwner = null;

/**
 * Returns attachment metadata only when it belongs to the currently active chat.
 *
 * @returns {Object|null} Current chat attachment, if one is active.
 */
function getChatAttachmentState() {
  return currentChatAttachmentOwner === sessionId ? currentChatAttachment : null;
}

/**
 * Refreshes the Knowledge tree pin indicators after attachment state changes.
 *
 * @returns {void} No value.
 */
function refreshKnowledgeAttachmentIndicators() {
  if (typeof renderKnowledgeTree === 'function') renderKnowledgeTree();
}


/**
 * Synchronizes the chat UI after a full-text attachment has been pinned.
 *
 * @param {string} targetChatId - Chat that owns the newly pinned attachment.
 * @returns {Promise<void>} Resolves after Knowledge-ON prompt state is displayed.
 * @throws {Error} If the default prompt cannot be refreshed.
 */
async function applyKnowledgeOnDefaultsForPinnedAttachment(targetChatId) {
  if (targetChatId !== sessionId) return;
  if (knowledgeChatState) knowledgeChatState.enabled = true;
  const knowledgeToggle = document.getElementById('chat-use-knowledge');
  if (knowledgeToggle) knowledgeToggle.checked = true;
  if (typeof resetSystemPromptToTemplate === 'function') {
    await resetSystemPromptToTemplate({silent: true});
  } else if (typeof loadSystemPrompt === 'function') {
    await loadSystemPrompt();
  }
}

/**
 * Reads a JSON API response and raises its backend detail on failure.
 *
 * @param {Response} response - HTTP response from a chat-attachment endpoint.
 * @param {string} fallback - Message used when the response has no detail.
 * @returns {Promise<Object>} Parsed response object.
 * @throws {Error} When the request is unsuccessful.
 */
async function readChatAttachmentResponse(response, fallback) {
  return readApiJson(response, fallback);
}

/**
 * Renders the active chat attachment strip using public metadata only.
 *
 * @returns {void} No value.
 */
function renderChatAttachment() {
  if (!chatAttachmentsElement) return;
  chatAttachmentsElement.replaceChildren();
  if (!currentChatAttachment) {
    chatAttachmentsElement.hidden = true;
    if (chatAttachmentDropHint) {
      chatAttachmentDropHint.textContent = 'Drop one PDF or TXT anywhere in the chat to attach it temporarily.';
    }
    return;
  }

  const attachment = currentChatAttachment;
  chatAttachmentsElement.hidden = false;
  if (chatAttachmentDropHint) {
    chatAttachmentDropHint.textContent = 'Drop another PDF or TXT to replace this temporary attachment.';
  }
  const row = document.createElement('div');
  row.className = 'chat-attachment-item';

  const icon = document.createElement('span');
  icon.className = 'chat-attachment-file-icon';
  icon.textContent = attachment.file_type === 'pdf' ? 'PDF' : 'TXT';
  icon.setAttribute('aria-hidden', 'true');

  const details = document.createElement('div');
  details.className = 'chat-attachment-details';
  const name = document.createElement('div');
  name.className = 'chat-attachment-name';
  name.textContent = attachment.filename || 'Attached document';
  name.title = name.textContent;
  const description = document.createElement('div');
  description.className = 'chat-attachment-description';
  const estimated = Number(attachment.estimated_tokens || 0).toLocaleString();
  description.textContent = `${Number(attachment.character_count || 0).toLocaleString()} characters · ~${estimated} tokens`;

  const lifetimeNote = document.createElement('div');
  lifetimeNote.className = 'chat-attachment-lifetime';
  lifetimeNote.textContent = 'Temporary attachment – will be deleted as soon as you delete the chat';
  details.append(name, description, lifetimeNote);

  const state = document.createElement('span');
  state.className = `chat-attachment-state chat-attachment-state--${attachment.mode || 'pending'}`;
  if (attachment.mode === 'pinned') {
    state.textContent = 'Full text pinned';
    state.title = 'The complete extracted text is included with every chat request.';
  } else if (attachment.mode === 'embedded') {
    state.textContent = `Embedded · ${Number(attachment.chunk_count || 0).toLocaleString()} chunks`;
    state.title = 'Retrieved temporarily from this chat’s private vector index.';
  } else {
    state.textContent = 'Pending choice';
    state.title = 'Choose full-text pinning or temporary embedding.';
  }

  const pin = document.createElement('button');
  pin.type = 'button';
  pin.className = 'chat-attachment-action';
  pin.textContent = attachment.mode === 'pinned' ? 'Embed' : 'Pin full text';
  pin.title = attachment.mode === 'pinned'
    ? 'Switch this document to temporary embedding'
    : 'Recheck context and pin the complete text';
  pin.addEventListener('click', async () => {
    const targetMode = attachment.mode === 'pinned' ? 'embedded' : 'pinned';
    try {
      await updateChatAttachmentMode(targetMode);
    } catch (error) {
      runtimeElement.textContent = error.message || String(error);
      if (targetMode === 'pinned' && typeof isContextLimitInfoMessage === 'function'
          && isContextLimitInfoMessage(error?.message || error)) {
        appendAppLog(
          'CHAT',
          'The document no longer fits in the remaining model context. Increase the model context, use temporary embedding, or start a new chat.',
          false,
          'info',
        );
      }
      if (targetMode === 'pinned') {
        const budget = await getChatAttachmentContextBudget().catch(() => ({}));
        showChatAttachmentDecision(currentChatAttachment, {
          available_context_tokens: budget.context_left,
          required_context_tokens: currentChatAttachment?.required_context_tokens,
          answer_reserve_tokens: 256,
        });
      }
    }
  });

  const remove = document.createElement('button');
  remove.type = 'button';
  remove.className = 'chat-attachment-remove';
  remove.textContent = '×';
  remove.title = 'Remove this temporary chat attachment';
  remove.setAttribute('aria-label', `Remove ${attachment.filename || 'attachment'}`);
  remove.addEventListener('click', () => removeChatAttachment().catch(error => {
    runtimeElement.textContent = error.message || String(error);
  }));

  row.append(icon, details, state, pin, remove);
  chatAttachmentsElement.appendChild(row);
}

/**
 * Reloads attachment metadata for the active chat after startup or chat switching.
 *
 * @returns {Promise<void>} Resolves after the attachment strip is refreshed.
 */
async function refreshChatAttachment() {
  if (!sessionId || !chatAttachmentsElement) return;
  const requestedChatId = sessionId;
  if (currentChatAttachmentOwner !== requestedChatId) {
    currentChatAttachment = null;
    currentChatAttachmentOwner = requestedChatId;
    renderChatAttachment();
    refreshKnowledgeAttachmentIndicators();
  }
  try {
    const response = await fetchWithTimeout(
      `/api/chats/${encodeURIComponent(requestedChatId)}/attachments`
    );
    const payload = await readChatAttachmentResponse(response, 'Could not load chat attachment');
    if (requestedChatId !== sessionId) return;
    currentChatAttachment = payload.attachment || null;
    currentChatAttachmentOwner = requestedChatId;
    renderChatAttachment();
    refreshKnowledgeAttachmentIndicators();
  } catch (error) {
    // The attachment is optional UI state. A transient status failure must
    // not hide a previously loaded attachment or interrupt chat navigation.
    if (requestedChatId === sessionId) renderChatAttachment();
    console.warn('Could not refresh chat attachment status:', error);
  }
}

/**
 * Reads the current chat's remaining context from the live model status.
 *
 * @returns {Promise<Object>} Current context status payload.
 * @throws {Error} If the status request fails.
 */
async function getChatAttachmentContextBudget() {
  const response = await fetchWithTimeout(
    `/api/status?session_id=${encodeURIComponent(sessionId)}`
  );
  return readChatAttachmentResponse(response, 'Could not read the current context budget');
}

/**
 * Opens the context decision dialog and describes the token budget.
 *
 * @param {Object|null} attachment - Public attachment information.
 * @param {Object} decision - Context budget returned by the upload endpoint.
 * @param {Object} options - Optional overflow state for a later conversation turn.
 * @returns {void} No value.
 */
function showChatAttachmentDecision(attachment, decision = {}, options = {}) {
  if (!chatAttachmentDecisionDialog || !attachment) return;
  const required = Number(decision.required_context_tokens || attachment.required_context_tokens || 0);
  const available = Number(decision.available_context_tokens ?? 0);
  const answerReserve = Number(decision.answer_reserve_tokens || 256);
  if (chatAttachmentDecisionTitle) {
    chatAttachmentDecisionTitle.textContent = options.pending
      ? 'Choose how to use this document'
      : 'Document does not fit in the remaining context';
  }
  chatAttachmentDecisionDetails.textContent = options.pending
    ? `${attachment.filename || 'This document'} is saved for this chat but has not been added to the model context. Choose full-text pinning after increasing the context, or embed the document temporarily. A message cannot be sent until you choose.`
    : options.overflow
      ? `${attachment.filename || 'The pinned document'} no longer leaves enough room beside the growing conversation. Choose temporary embedding, or increase the model context and pin it again. Resend your message after making the change.`
      : `The complete document needs about ${required.toLocaleString()} tokens including the 10% safety margin, plus at least ${answerReserve.toLocaleString()} tokens reserved for an answer. ${available.toLocaleString()} tokens are currently available. You can increase the context size or embed the document temporarily.`;
  chatAttachmentDecisionDialog.dataset.chatId = sessionId;
  if (!chatAttachmentDecisionDialog.open) chatAttachmentDecisionDialog.showModal();
}

/**
 * Uploads and parses exactly one dropped PDF or TXT for the active chat.
 *
 * @param {File} file - One local PDF or TXT file selected by drag/drop.
 * @returns {Promise<void>} Resolves after parsing and the context decision.
 * @throws {Error} If upload, parsing, or context assessment fails.
 */
async function uploadChatAttachment(file) {
  if (!file || isGenerating || switchingChat) return;
  if (!/\.(pdf|txt)$/i.test(file.name || '')) {
    throw new Error('Only one PDF or TXT file can be attached to a chat.');
  }
  if (currentChatAttachment && !window.confirm(
    `Replace "${currentChatAttachment.filename}" with "${file.name}"? The previous temporary attachment will be deleted.`
  )) return;

  const targetChatId = sessionId;
  const formData = new FormData();
  formData.append('file', file, file.name);
  formData.append('message', inputElement.value || '');
  runtimeElement.textContent = `Parsing ${file.name}…`;
  const response = await fetchWithTimeout(
    `/api/chats/${encodeURIComponent(targetChatId)}/attachments`,
    15 * 60 * 1000,
    {method: 'POST', body: formData}
  );
  const payload = await readChatAttachmentResponse(response, 'Could not attach the document');
  if (targetChatId !== sessionId) return;
  currentChatAttachment = payload.attachment || null;
  currentChatAttachmentOwner = targetChatId;
  renderChatAttachment();
  refreshKnowledgeAttachmentIndicators();
  const decision = payload.decision || {};
  if (!decision.fits) {
    appendAppLog(
      'CHAT',
      'The attachment does not fit in the remaining model context. Increase the model context, use temporary embedding, or start a new chat.',
      false,
      'info',
    );
    showChatAttachmentDecision(currentChatAttachment, decision);
    runtimeElement.textContent = 'Document parsed and held temporarily. Choose how to use it.';
  } else {
    await applyKnowledgeOnDefaultsForPinnedAttachment(targetChatId);
    runtimeElement.textContent = `${file.name} pinned as full chat context. Knowledge is enabled.`;
    await refreshContextStats();
  }
}

/**
 * Changes the active attachment between full-text pinning and temporary RAG.
 *
 * @param {'pinned'|'embedded'} mode - Target attachment mode.
 * @returns {Promise<void>} Resolves after backend indexing or context validation.
 * @throws {Error} If the target mode cannot be activated.
 */
async function updateChatAttachmentMode(mode) {
  const targetChatId = sessionId;
  runtimeElement.textContent = mode === 'embedded' ? 'Embedding document temporarily…' : 'Checking context and pinning the full document…';
  const response = await fetchWithTimeout(
    `/api/chats/${encodeURIComponent(targetChatId)}/attachments`,
    30 * 60 * 1000,
    {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({mode, message: inputElement.value || ''}),
    }
  );
  const payload = await readChatAttachmentResponse(response, 'Could not update chat attachment');
  if (targetChatId !== sessionId) return;
  currentChatAttachment = payload.attachment || null;
  currentChatAttachmentOwner = targetChatId;
  renderChatAttachment();
  refreshKnowledgeAttachmentIndicators();
  if (chatAttachmentDecisionDialog?.open) chatAttachmentDecisionDialog.close();
  if (mode === 'pinned') {
    await applyKnowledgeOnDefaultsForPinnedAttachment(targetChatId);
  }
  runtimeElement.textContent = mode === 'embedded'
    ? 'Document embedded in this chat’s private temporary index.'
    : 'Complete document pinned to this chat. Knowledge is enabled.';
  await refreshContextStats();
}

/**
 * Pins a permanent Knowledge document as a chat-owned full-text snapshot.
 *
 * If the snapshot does not fit, the normal context/temporary-embedding decision
 * dialog is shown. This operation never changes Knowledge retrieval selection.
 *
 * @param {string} documentId - Permanent Knowledge document identifier.
 * @param {string} filename - Document display name.
 * @returns {Promise<void>} Resolves after pinning or the decision dialog opens.
 * @throws {Error} If the document cannot be attached.
 */
async function attachKnowledgeDocumentToChat(documentId, filename) {
  if (!sessionId || isGenerating || switchingChat) {
    throw new Error('Wait until the current chat is ready before pinning a Knowledge document.');
  }
  const targetChatId = sessionId;
  const activeAttachment = getChatAttachmentState();
  const sameDocument = activeAttachment?.source_kind === 'knowledge_library'
    && String(activeAttachment.source_document_id || '') === String(documentId);

  if (sameDocument && activeAttachment.mode === 'pinned') {
    await removeChatAttachment();
    return;
  }
  if (sameDocument && ['pending', 'embedded'].includes(activeAttachment.mode)) {
    try {
      await updateChatAttachmentMode('pinned');
    } catch (error) {
      runtimeElement.textContent = error.message || String(error);
      if (typeof isContextLimitInfoMessage === 'function'
          && isContextLimitInfoMessage(error?.message || error)) {
        appendAppLog(
          'CHAT',
          'The model context limit has been reached while pinning this document. Increase the model context, use temporary embedding, or start a new chat.',
          false,
          'info',
        );
      }
      const budget = await getChatAttachmentContextBudget().catch(() => ({}));
      showChatAttachmentDecision(activeAttachment, {
        available_context_tokens: budget.context_left,
        required_context_tokens: activeAttachment.required_context_tokens,
        answer_reserve_tokens: 256,
      });
    }
    return;
  }

  if (activeAttachment && !window.confirm(
    `Replace "${activeAttachment.filename || 'the current attachment'}" with "${filename}"? `
    + 'The current chat-owned attachment and its temporary vectors will be deleted.'
  )) return;

  const formData = new FormData();
  formData.append('message', inputElement.value || '');
  runtimeElement.textContent = `Checking ${filename} against the available chat context…`;
  const response = await fetchWithTimeout(
    `/api/chats/${encodeURIComponent(targetChatId)}/attachments/from-knowledge/${encodeURIComponent(documentId)}`,
    15 * 60 * 1000,
    {method: 'POST', body: formData}
  );
  const payload = await readChatAttachmentResponse(response, 'Could not pin Knowledge document');
  if (targetChatId !== sessionId) return;
  currentChatAttachment = payload.attachment || null;
  currentChatAttachmentOwner = targetChatId;
  renderChatAttachment();
  refreshKnowledgeAttachmentIndicators();
  const decision = payload.decision || {};
  if (!decision.fits) {
    appendAppLog(
      'CHAT',
      'The Knowledge document does not fit in the remaining model context. Increase the model context, use temporary embedding, or start a new chat.',
      false,
      'info',
    );
    showChatAttachmentDecision(currentChatAttachment, decision);
    runtimeElement.textContent = `${filename} is too large for the remaining context. Choose context expansion or temporary embedding.`;
  } else {
    await applyKnowledgeOnDefaultsForPinnedAttachment(targetChatId);
    runtimeElement.textContent = `${filename} pinned as full chat context. Knowledge is enabled; the permanent Knowledge document remains unchanged.`;
    await refreshContextStats();
  }
}

/**
 * Removes the current chat attachment and all backend-owned temporary data.
 *
 * @returns {Promise<void>} Resolves after deletion is confirmed by the backend.
 * @throws {Error} If cleanup fails.
 */
async function removeChatAttachment() {
  if (!currentChatAttachment) return;
  // The attachment strip's remove control is the explicit user action; no
  // additional confirmation is needed because the permanent Knowledge source
  // is never modified by deleting this chat-owned copy.
  const targetChatId = sessionId;
  const response = await fetch(`/api/chats/${encodeURIComponent(targetChatId)}/attachments`, {
    method: 'DELETE',
  });
  await readChatAttachmentResponse(response, 'Could not remove chat attachment');
  if (targetChatId !== sessionId) return;
  currentChatAttachment = null;
  currentChatAttachmentOwner = targetChatId;
  renderChatAttachment();
  refreshKnowledgeAttachmentIndicators();
  runtimeElement.textContent = 'Chat attachment removed.';
  await refreshContextStats();
}

/**
 * Handles native files dropped onto the chat or composer area.
 *
 * @param {DragEvent} event - Browser drag/drop event.
 * @returns {void} No value.
 */
function handleChatAttachmentDrop(event) {
  const files = Array.from(event.dataTransfer?.files || []);
  if (!files.length) return;
  event.preventDefault();
  event.stopPropagation();
  event.currentTarget.classList.remove('chat-file-drop-active');
  if (files.length !== 1) {
    runtimeElement.textContent = 'Drop exactly one PDF or TXT document into a chat.';
    return;
  }
  uploadChatAttachment(files[0]).catch(error => {
    runtimeElement.textContent = error.message || String(error);
    if (typeof isContextLimitInfoMessage === 'function'
        && isContextLimitInfoMessage(error?.message || error)) {
      appendAppLog(
        'CHAT',
        'The attachment exceeds the remaining model context. Increase the model context, use temporary embedding, or start a new chat.',
        false,
        'info',
      );
    }
  });
}

/**
 * Installs one file-drop target without interfering with sidebar drag operations.
 *
 * @param {HTMLElement|null} target - Chat or composer drop target.
 * @returns {void} No value.
 */
function installChatAttachmentDropTarget(target) {
  if (!target) return;
  target.addEventListener('dragover', event => {
    if (!Array.from(event.dataTransfer?.types || []).includes('Files')) return;
    if (isGenerating || switchingChat) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
    target.classList.add('chat-file-drop-active');
  });
  target.addEventListener('dragleave', event => {
    if (!target.contains(event.relatedTarget)) target.classList.remove('chat-file-drop-active');
  });
  target.addEventListener('drop', handleChatAttachmentDrop);
  target.addEventListener('dragend', () => target.classList.remove('chat-file-drop-active'));
}

installChatAttachmentDropTarget(chatElement);
installChatAttachmentDropTarget(composerWrapElement);

chatAttachmentEmbedButton?.addEventListener('click', () => {
  updateChatAttachmentMode('embedded').catch(error => {
    runtimeElement.textContent = error.message || String(error);
  });
});
chatAttachmentOpenSettingsButton?.addEventListener('click', () => {
  if (chatAttachmentDecisionDialog?.open) chatAttachmentDecisionDialog.close();
  setSettingsPanelOpen(true);
  runtimeElement.textContent = 'Increase the model context in Model setup, then choose Pin full text on the attachment.';
});
chatAttachmentCancelButton?.addEventListener('click', () => {
  if (chatAttachmentDecisionDialog?.open) chatAttachmentDecisionDialog.close();
});

