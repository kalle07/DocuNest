/**
 * @fileoverview Application initialization and top-level DOM event wiring. This file must load last.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

/**
 * Initializes application state, restores chat history, and wires the interface.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function initialize() {
  let nativeInboxPollingStarted = false;
  reportBrowserStorageUnavailable();
  // Restore the browser's conversation independently of model availability.
  // Server-side session messages survive model unload/reload operations.
  setModelStatus('unloaded');
  statusElement.textContent = 'Connecting to local server…';
  runtimeElement.textContent = 'Select a GGUF model using Open GGUF in the upper-left controls.';
  await loadSystemPrompt().catch(error => { runtimeElement.textContent = error.message || String(error); });

  while (true) {
    try {
      const response = await fetchWithTimeout(
        `/api/status?session_id=${encodeURIComponent(sessionId)}`
      );
      const status = await readApiJson(response, `Status request failed (${response.status}).`);
      // The HTTP server responds before the chat, embedder and reranker finish
      // their initial restore. Wait for the backend's terminal readiness flag,
      // not a guessed delay, before starting the optional native import inbox.
      // A browser opened later receives the same completed flag and starts
      // polling immediately on its first successful status response.
      if (!nativeInboxPollingStarted && status.startup_models_ready === true) {
        startNativeImportInboxPolling();
        nativeInboxPollingStarted = true;
      }
      await syncSystemPromptFromLoadedModel(status);
      const loadStatus = status.load_status || (status.loaded ? 'ready' : 'loading');
      modelContextSize = Number(status.context_size) || 0;
      // Hydrate the setup panel from the active model only when the page has
      // no selected GGUF yet. Never replace a user's newly selected model with
      // metadata from the previously loaded model during status polling.
      if (status.model_metadata && status.model_path && !selectedModelInfo) {
        populateModelSetup(status.model_metadata, {showPanel: false});
        selectedModelPath = status.model_path;
        if (status.runtime_settings) applyRuntimeSettingsToPanel(status.runtime_settings);
      } else if (status.model_metadata && status.model_path) {
        syncLoadedMtpRuntimeStatus(status.model_metadata);
      }
      // A null report means a new load has started or no model has been
      // measured yet; clear stale recommendations from the previous load.
      renderModelLoadReport(status.model_load_report || null);
      stopButton.title = status.stop_supported
        ? 'Stop generation using the native llama.cpp abort callback.'
        : 'Stop at the next token boundary; native abort callback is unavailable in this build.';
      setThinking(status.thinking_enabled);
      updateTokenStats({
        speed: status.speed_tokens_per_second,
        used: status.context_used,
        left: status.context_left,
        contextSize: status.context_size,
        isEstimate: status.context_is_estimate
      });

      if (!historyRestored) {
        try {
          await initializeChatLibrary();
        } catch (historyError) {
          runtimeElement.textContent = `Chat library could not be restored: ${historyError.message}`;
        }
      }

      setModelStatus(loadStatus);
      if (loadStatus === 'ready' && status.loaded) {
        statusElement.textContent = status.model_name || 'Model loaded';
        if (!isGenerating && !modelActionPending) {
          runtimeElement.textContent = lastKnowledgeRetrievalStatus;
        }
      } else if (loadStatus === 'loading') {
        const elapsed = Number(status.load_elapsed_seconds) || 0;
        statusElement.textContent = status.requested_model_name || 'Loading model…';
        const phaseLabels = {
          waiting_for_gpu: 'Waiting for GPU resources',
          unloading_previous_model: 'Closing the previous model',
          validating_model: 'Validating GGUF settings',
          constructing_native_model: 'Initializing native llama.cpp model',
          closing_cancelled_model: 'Closing cancelled native model',
          validating_loaded_model: 'Validating the initialized model',
        };
        const phaseLabel = phaseLabels[status.load_phase] || 'Initializing GGUF model';
        runtimeElement.textContent = elapsed > 0
          ? `${phaseLabel}… ${elapsed.toFixed(0)} seconds`
          : `${phaseLabel}…`;
      } else if (loadStatus === 'unloading') {
        statusElement.textContent = 'Unloading model…';
        runtimeElement.textContent = status.load_phase === 'closing_native_model'
          ? 'Closing the native model. This cleanup cannot be interrupted safely; conversation history is being kept.'
          : 'Releasing model resources… Conversation history is being kept.';
      } else if (loadStatus === 'unloaded') {
        statusElement.textContent = 'Model unloaded';
        runtimeElement.textContent = 'Conversation history retained. Open a GGUF model to continue.';
      } else if (loadStatus === 'error') {
        statusElement.textContent = 'Model operation failed';
        runtimeElement.textContent = status.load_error || 'Unknown model initialization error.';
      }
    } catch (error) {
      statusElement.textContent = 'Connecting to local server…';
      runtimeElement.textContent = 'Waiting for the local server to become available…';
    }

    await delay(STARTUP_POLL_INTERVAL_MS);
  }
}


formElement.addEventListener('submit', event => {
  event.preventDefault();
  sendMessage(inputElement.value);
});

// The checkbox is an ordinary send option. Toggling it never opens a dialog;
// sendMessage() opens Knowledge Search only after the user submits a message
// while the option is checked.


inputElement.addEventListener('input', resizeInput);
inputElement.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    formElement.requestSubmit();
  }
});

openModelButton.addEventListener('click', openModel);
toggleSettingsButton?.addEventListener('click', () => setSettingsPanelOpen(!settingsPanelOpen));
loadSelectedModelButton.addEventListener('click', loadSelectedModel);
applySuggestedValuesButton.addEventListener('click', applyRecommendedSettings);
copyRecommendedValuesButton?.addEventListener('click', async () => {
  const values = document.getElementById('load-recommended-values')?.value || '';
  if (!values) return;
  try {
    await copyTextToClipboard(values);
    showCopiedFeedback(copyRecommendedValuesButton);
  } catch (error) {
    runtimeElement.textContent = `Could not copy suggested settings: ${error.message}`;
  }
});
cancelModelSelectionButton.addEventListener('click', cancelModelSelection);
closeSettingsButton.addEventListener('click', () => setSettingsPanelOpen(false));
cpuMoeToggle.addEventListener('change', syncMoeSettings);
mtpToggle.addEventListener('change', syncMtpSettings);
unloadModelButton.addEventListener('click', unloadModel);
stopButton.addEventListener('click', stopGeneration);

thinkToggle.addEventListener('click', async () => {
  try {
    await updateThinking(!thinkingEnabled);
  } catch (error) {
    runtimeElement.textContent = error.message;
  }
});

newChatButton.addEventListener('click', () => {
  createChat().catch(error => { runtimeElement.textContent = error.message || String(error); });
});

newTopicButton.addEventListener('click', () => {
  createFolder().catch(error => { runtimeElement.textContent = error.message || String(error); });
});

chatTreeElement.addEventListener('click', event => {
  const actionButton = event.target.closest('[data-tree-action]');
  if (!actionButton) return;
  const action = actionButton.dataset.treeAction;
  const chatId = actionButton.dataset.chatId;
  const folderId = actionButton.dataset.folderId;

  if (action === 'select-chat') {
    activateChat(chatId).catch(error => { runtimeElement.textContent = error.message || String(error); });
  } else if (action === 'rename-chat') {
    renameChat(chatId).catch(error => { runtimeElement.textContent = error.message || String(error); });
  } else if (action === 'delete-chat') {
    deleteChat(chatId).catch(error => { runtimeElement.textContent = error.message || String(error); });
  } else if (action === 'toggle-folder') {
    if (collapsedFolders.has(folderId)) collapsedFolders.delete(folderId);
    else collapsedFolders.add(folderId);
    renderChatLibrary();
  } else if (action === 'new-chat-in-folder') {
    createChat(folderId).catch(error => { runtimeElement.textContent = error.message || String(error); });
  } else if (action === 'new-folder-in-folder') {
    createFolder(folderId).catch(error => { runtimeElement.textContent = error.message || String(error); });
  } else if (action === 'rename-folder') {
    renameFolder(folderId).catch(error => { runtimeElement.textContent = error.message || String(error); });
  } else if (action === 'delete-folder') {
    deleteFolder(folderId).catch(error => { runtimeElement.textContent = error.message || String(error); });
  }
});

chatLibraryPanel.addEventListener('dragstart', event => {
  if (event.target.closest('[data-ignore-chat-drop="true"]')) return;
  const draggable = event.target.closest('[data-drag-kind][data-drag-id]');
  if (!draggable || isGenerating || switchingChat) {
    event.preventDefault();
    return;
  }
  // Clicking a tree action should invoke the action, not start a drag.
  if (event.target.closest('.chat-tree-action, .chat-folder-toggle')) {
    event.preventDefault();
    return;
  }
  const payload = {kind: draggable.dataset.dragKind, id: draggable.dataset.dragId};
  event.dataTransfer.effectAllowed = 'copyMove';
  event.dataTransfer.setData('application/json', JSON.stringify(payload));
  draggable.classList.add('dragging-tree-item');
  chatLibraryPanel.classList.add('is-dragging-library-item');
});

chatLibraryPanel.addEventListener('dragover', event => {
  if (event.target.closest('[data-ignore-chat-drop="true"]')) return;
  if (isGenerating || switchingChat) return;
  event.preventDefault();
  const target = event.target.closest('[data-drop-folder-id]') || chatLibraryPanel;
  event.dataTransfer.dropEffect = event.ctrlKey || event.metaKey ? 'copy' : 'move';
  chatLibraryPanel.classList.add('drag-drop-active');
  chatLibraryPanel.querySelectorAll('.drop-target-active').forEach(item => {
    if (item !== target) item.classList.remove('drop-target-active');
  });
  target.classList.add('drop-target-active');
});

chatLibraryPanel.addEventListener('dragleave', event => {
  const target = event.target.closest('[data-drop-folder-id]');
  if (target && !target.contains(event.relatedTarget)) {
    target.classList.remove('drop-target-active');
  }
  if (!chatLibraryPanel.contains(event.relatedTarget)) {
    chatLibraryPanel.classList.remove('drag-drop-active');
    clearTreeDropHighlights();
  }
});

chatLibraryPanel.addEventListener('drop', event => {
  if (event.target.closest('[data-ignore-chat-drop="true"]')) return;
  if (isGenerating || switchingChat) return;
  event.preventDefault();
  const target = event.target.closest('[data-drop-folder-id]') || chatLibraryPanel;
  const targetFolderId = target.dataset.dropFolderId || null;
  let payload;
  try {
    payload = JSON.parse(event.dataTransfer.getData('application/json'));
  } catch (_) {
    clearTreeDropHighlights();
    return;
  }
  clearTreeDropHighlights();
  if (!payload || !['chat', 'folder'].includes(payload.kind) || !payload.id) return;
  const copy = Boolean(event.ctrlKey || event.metaKey);
  transferLibraryItem(payload.kind, payload.id, targetFolderId, copy)
    .catch(error => { runtimeElement.textContent = error.message || String(error); })
    .finally(clearTreeDropHighlights);
});

chatLibraryPanel.addEventListener('dragend', clearTreeDropHighlights);

document.querySelectorAll('.suggestion').forEach(button => {
  button.addEventListener('click', () => sendMessage(button.dataset.prompt || ''));
});

if (systemPromptInput) {
  systemPromptInput.addEventListener('input', scheduleSystemPromptSave);
  systemPromptInput.addEventListener('blur', () => {
    persistSystemPrompt().catch(error => { runtimeElement.textContent = error.message || String(error); });
  });
}
resetSystemPromptButton?.addEventListener('click', resetSystemPromptToTemplate);

// Native file-manager inbox polling starts after the backend reports that
// initial chat/embedder/reranker restoration has reached a terminal state.
initialize();
