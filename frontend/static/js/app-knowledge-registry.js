/**
 * @fileoverview Embedder registry UI, automatic library activation, and selective library creation.
 *
 * This module is loaded after app-knowledge-ingestion.js so it can reuse the
 * existing Knowledge API helpers, library controls, and ingestion job model.
 */
'use strict';

const knowledgeWizardSubmitButton = document.getElementById('submit-knowledge-library-wizard');
const knowledgeWizardSourceRefreshButton = document.getElementById('knowledge-wizard-refresh-source');
const knowledgeWizardAddFilesButton = document.getElementById('knowledge-wizard-add-files');
const knowledgeWizardAddFolderButton = document.getElementById('knowledge-wizard-add-folder');
const knowledgeWizardCancelButton = document.getElementById('cancel-knowledge-library-wizard');
const knowledgeWizardCloseButton = document.getElementById('close-knowledge-library-wizard');
const knowledgeRegisterEmbedderButton = document.getElementById('register-embedder');

const KNOWLEDGE_TERMINAL_JOB_STATES = new Set([
  'completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'
]);

/**
 * Renders the registered embedders and their immutable metadata in both selectors.
 *
 * @param {Object} status - Current Knowledge status payload.
 * @returns {void}
 */
function refreshKnowledgeEmbedderControls(status = {}) {
  const selectedId = knowledgeEmbedderSelect?.value
    || status.active_embedder_id || status.pending_embedder_id || status.embedder_id || '';
  const embedders = Array.isArray(knowledgeEmbedders) ? knowledgeEmbedders : [];
  const buildOptions = (select, placeholder, desired) => {
    if (!select) return;
    select.replaceChildren(new Option(placeholder, ''));
    for (const embedder of embedders) {
      const option = new Option(
        `${embedder.model_name} · ${Number(embedder.library_count || 0)} libraries`,
        embedder.id
      );
      select.appendChild(option);
    }
    select.value = embedders.some(item => item.id === desired) ? desired : '';
  };
  buildOptions(knowledgeEmbedderSelect, 'Select or register a GGUF', selectedId);
  buildOptions(knowledgeWizardEmbedder, 'Select registered embedder', selectedId);

  const selected = embedders.find(item => item.id === (knowledgeEmbedderSelect?.value || selectedId));
  const unregisterButton = document.getElementById('unregister-embedder');
  if (unregisterButton) unregisterButton.disabled = !selected;
  if (selected) {
    if (!isKnowledgeModelPathManual('embedder')) {
      setKnowledgeModelPath('embedder', selected.model_path || '', 'profile');
    }
    if (knowledgeEmbedderDetails) {
      const dimension = selected.embedding_dimension || selected.metadata_embedding_length || 'not detected';
      const filename = String(selected.model_path || '').split(/[\\/]/).pop() || '—';
      knowledgeEmbedderDetails.textContent = [
        `Model: ${selected.model_name}`,
        `Filename: ${filename}`,
        `Dimensions: ${dimension}`,
        `Database: ${selected.database_name || '—'}`,
        `Location: ${selected.model_path || '—'}`,
      ].join('\n');
    }
  } else if (knowledgeEmbedderDetails) {
    knowledgeEmbedderDetails.textContent = embedders.length
      ? 'Select a registered embedder to inspect its identity, database and model location.'
      : 'No embedder registered. Browse to a GGUF file and select Register GGUF.';
  }
  if (knowledgeWizardEmbedder && selected) knowledgeWizardEmbedder.value = selected.id;
}

/**
 * Registers the GGUF currently entered in the embedder path field.
 *
 * @returns {Promise<Object>} The registered embedder record.
 */
async function registerCurrentKnowledgeEmbedder() {
  const modelPath = String(knowledgeEmbedderPath?.value || '').trim();
  if (!modelPath) throw new Error('Select an embedding GGUF file first.');
  knowledgeEmbedderStatus.textContent = 'Starting embedder registration…';
  let result;
  try {
    result = await runKnowledgeModelOperation(
      'knowledge.embedder.register', 'embedder', knowledgeEmbedderStatus,
      ({request}) => request('/api/knowledge/embedders/register', {
        method: 'POST', body: JSON.stringify({model_path: modelPath})
      })
    );
  } catch (error) {
    const message = `Registration failed: ${error.message || error}`;
    knowledgeEmbedderStatus.textContent = message;
    throw error;
  }
  if (!result) return null;
  if (!result.embedder?.id) throw new Error('The embedder registry did not return an identity.');

  // Publish the successful registration to the UI before any profile/library
  // activation work can fail. The registered model and selected external path
  // must survive a temporarily blocked activation.
  if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = result.embedder.id;
  if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = result.embedder.id;
  setKnowledgeModelPath('embedder', result.embedder.model_path || modelPath, 'profile');
  const registeredRecord = {...result.embedder, library_count: Number(result.embedder.library_count || 0)};
  const existingIndex = knowledgeEmbedders.findIndex(item => item.id === registeredRecord.id);
  if (existingIndex >= 0) knowledgeEmbedders.splice(existingIndex, 1, registeredRecord);
  else knowledgeEmbedders = [...knowledgeEmbedders, registeredRecord];
  refreshKnowledgeEmbedderControls();

  const registrationWarnings = [];
  if (result.warning) registrationWarnings.push(`Registration warning: ${result.warning}`);
  try {
    await refreshKnowledgeStatus();
  } catch (error) {
    registrationWarnings.push(`Registry refresh is pending: ${error.message || error}`);
    const latestIndex = knowledgeEmbedders.findIndex(item => item.id === registeredRecord.id);
    if (latestIndex < 0) knowledgeEmbedders.push(registeredRecord);
    if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = registeredRecord.id;
    if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = registeredRecord.id;
    refreshKnowledgeEmbedderControls();
  }

  // Claim the one empty bootstrap library when present. New libraries are
  // created by the cancellable profile-activation request below, so native
  // model construction is never hidden inside an untracked registration step.
  const matchingLibrary = knowledgeLibraries.find(item => item.embedder_id === result.embedder.id);
  const emptyStarter = !matchingLibrary && knowledgeLibraries.find(item =>
    item.id === 'default' && !item.embedder_id
      && Number(item.document_count || 0) === 0 && Number(item.topic_count || 0) === 0
  );
  if (emptyStarter) {
    try {
      if (emptyStarter.name !== result.embedder.model_name) {
        await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(emptyStarter.id)}`, {
          method: 'PATCH', body: JSON.stringify({name: result.embedder.model_name}),
        });
      }
      await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(emptyStarter.id)}/assign-embedder`, {
        method: 'POST', body: JSON.stringify({embedder_id: result.embedder.id}),
      });
      await refreshKnowledgeStatus();
    } catch (error) {
      registrationWarnings.push(`Initial library assignment is pending: ${error.message || error}`);
    }
  }
  knowledgeEmbedderStatus.textContent = `Registered: ${result.embedder.model_name} · filename-based identity`
    + (registrationWarnings.length ? ` · Warning: ${registrationWarnings.join(' · ')}` : '');
  return result.embedder;
}


/**
 * Activates an embedder's preferred library and synchronizes its profile across parser,
 * chat and the initial library-management scope.
 *
 * @param {string} embedderId - Registered embedder identity.
 * @param {number|null} gpuLayers - Requested GPU layer count, or null to reuse the current placement.
 * @returns {Promise<Object>} Activated library information.
 */
async function activateDefaultLibraryForEmbedder(embedderId, gpuLayers = null) {
  const layers = gpuLayers === null ? null : Number(gpuLayers);
  const activated = await runKnowledgeModelOperation(
    'knowledge.embedder.activate', 'embedder', knowledgeEmbedderStatus,
    async ({request}) => {
      const defaultResult = await knowledgeApi(
        `/api/knowledge/embedders/${encodeURIComponent(embedderId)}/default-library`
      );
      let library = defaultResult.library;
      let activation = null;
      if (!library) {
        const emptyStarter = knowledgeLibraries.find(item =>
          item.id === 'default' && !item.embedder_id
            && Number(item.document_count || 0) === 0 && Number(item.topic_count || 0) === 0
        );
        if (emptyStarter) {
          const selected = knowledgeEmbedders.find(item => item.id === embedderId);
          if (selected && emptyStarter.name !== selected.model_name) {
            await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(emptyStarter.id)}`, {
              method: 'PATCH', body: JSON.stringify({name: selected.model_name}),
            });
          }
          const assigned = await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(emptyStarter.id)}/assign-embedder`, {
            method: 'POST', body: JSON.stringify({embedder_id: embedderId}),
          });
          library = assigned.library;
        } else {
          const embedder = knowledgeEmbedders.find(item => item.id === embedderId);
          if (!embedder) throw new Error('Registered embedder was not found.');
          const created = await request('/api/knowledge/libraries', {
            method: 'POST',
            body: JSON.stringify({name: embedder.model_name, embedder_id: embedderId, n_gpu_layers: layers}),
          });
          library = created.library;
          activation = created.activation || null;
        }
      }
      if (!library?.id) throw new Error('Could not resolve a library for this embedder.');
      if (!activation) {
        activation = await request(
          `/api/knowledge/libraries/${encodeURIComponent(library.id)}/activate`,
          {method: 'POST', body: JSON.stringify({n_gpu_layers: layers})}
        );
      }
      return {library, activation};
    }
  );
  if (!activated) return null;
  const {library, activation: activeProfile} = activated;

  const previousChatLibraryId = knowledgeChatState?.library_id || '';
  const chatLibraryChanged = Boolean(knowledgeChatState && previousChatLibraryId !== library.id);
  if (knowledgeChatState) {
    knowledgeChatState.library_id = library.id;
    if (chatLibraryChanged) {
      knowledgeChatState.selection = [];
      knowledgeChatState.profiles = [];
    }
  }

  // Synchronize all profile scopes only after the backend has committed the
  // model and database pair. Management still retains every available library.
  await refreshKnowledgeStatus();
  if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = embedderId;
  if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = embedderId;
  setKnowledgeModelPath('embedder', activeProfile.model_path || embedderPathForId(embedderId), 'profile');

  if (knowledgeLibrarySelect && knowledgeLibraries.some(item => item.id === library.id)) {
    knowledgeLibrarySelect.value = library.id;
  }
  if (ingestLibrarySelect && knowledgeLibraries.some(item => item.id === library.id)) {
    ingestLibrarySelect.value = library.id;
    ingestKnowledgeTree = await knowledgeApi(
      `/api/knowledge/libraries/${encodeURIComponent(library.id)}/tree`
    );
    if (typeof renderIngestTopicOptions === 'function') renderIngestTopicOptions(ingestKnowledgeTree);
  }

  knowledgeManagerLibraryId = library.id;
  if (knowledgeManagerLibrarySelect && knowledgeLibraries.some(item => item.id === library.id)) {
    knowledgeManagerLibrarySelect.value = library.id;
  }
  await loadKnowledgeManagerTree(library.id);

  if (knowledgeChatState) {
    if (chatLibraryChanged) await loadKnowledgeTree(library.id);
    if (chatLibraryChanged) await saveKnowledgeChatSettings({strict: true});
  }
  knowledgeEmbedderLoaded = true;
  updateKnowledgeModeButtons();
  await refreshKnowledgeStatus();
  return activeProfile;
}


/**
 * Resolves the registered GGUF path for an embedder identity.
 *
 * @param {string} embedderId - Registered embedder identity.
 * @returns {string} Resolved model path or an empty string.
 */
function embedderPathForId(embedderId) {
  return knowledgeEmbedders.find(item => item.id === embedderId)?.model_path || '';
}

/**
 * Restores the selectors and model indicators from the backend's committed profile.
 *
 * A cancelled replacement may have safely unloaded the old native instance before
 * the new constructor was cancelled. In that case the active profile/database stay
 * unchanged, while model residency correctly reports that no instance is loaded.
 *
 * @param {string} [message] - Optional status text shown after refreshing backend state.
 * @returns {Promise<Object>} The latest Knowledge status payload.
 */
async function restoreKnowledgeEmbedderSelection(message = '') {
  // Registration is independent from activation. Preserve the user's pending
  // choice and browsed path when a profile switch is temporarily blocked.
  const requestedId = knowledgeEmbedderSelect?.value || knowledgeWizardEmbedder?.value || '';
  const requestedPath = String(knowledgeEmbedderPath?.value || '').trim();
  const requestedPathSource = knowledgeEmbedderPath?.dataset.pathSource || 'profile';
  const requestedRecord = knowledgeEmbedders.find(item => item.id === requestedId);
  const status = await knowledgeApi('/api/knowledge/status');
  await refreshKnowledgeStatus();
  const registeredIds = new Set((status.embedders || []).map(item => item.id));
  if (requestedId && registeredIds.has(requestedId)) {
    const record = (knowledgeEmbedders || []).find(item => item.id === requestedId) || requestedRecord;
    if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = requestedId;
    if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = requestedId;
    setKnowledgeModelPath(
      'embedder', requestedPath || record?.model_path || '',
      requestedPathSource === 'manual' ? 'manual' : 'profile'
    );
    const activeRecord = (status.embedders || []).find(item => item.id === status.active_embedder_id);
    const activeDescription = status.embedder_loaded
      ? `Current active profile: ${status.embedder_name || activeRecord?.model_name || 'another embedder'} (${status.embedder_device || 'device unknown'}).`
      : 'No embedder instance is currently loaded.';
    knowledgeEmbedderStatus.textContent =
      `Activation pending for ${record?.model_name || requestedId}. ${message || 'The registration and selected model path were retained.'} ${activeDescription}`;
  } else {
    const activeId = status.active_embedder_id || '';
    if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = activeId;
    if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = activeId;
    if (message) {
      const residency = status.embedder_loaded
        ? `Embedder is loaded: ${status.embedder_name || 'active model'} (${status.embedder_device || 'device unknown'}).`
        : 'No embedder instance is currently loaded.';
      knowledgeEmbedderStatus.textContent = `${message} ${residency}`;
    }
  }
  updateKnowledgeModeButtons();
  return status;
}

/**
 * Selects and activates a registered embedder as the active Knowledge profile.
 *
 * @param {string} embedderId - Registered embedder identity.
 * @returns {Promise<void>}
 */
async function selectKnowledgeEmbedderProfile(embedderId) {
  if (!embedderId) return;
  knowledgeEmbedderSelect.disabled = true;
  if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.disabled = true;
  knowledgeEmbedderStatus.textContent = 'Checking selected embedder, verifying its GGUF, and preparing profile activation…';
  try {
    const activated = await activateDefaultLibraryForEmbedder(embedderId, null);
    if (!activated) {
      await restoreKnowledgeEmbedderSelection('Profile switch stopped; the previously active profile was retained.');
      return;
    }
    knowledgeEmbedderStatus.textContent = `Active profile: ${activated.embedder_name} · ${activated.library_name} · ${activated.gpu_layers === 0 ? 'CPU' : 'GPU'} · ready for embedding`;
  } catch (error) {
    const failureMessage = `PROFILE ACTIVATION FAILED: ${error.message || error}`;
    try {
      await restoreKnowledgeEmbedderSelection(failureMessage);
    } catch (_) {
      knowledgeEmbedderStatus.textContent = failureMessage;
    }
  } finally {
    knowledgeEmbedderSelect.disabled = false;
    if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.disabled = false;
  }
}

/**
 * Registers the current GGUF and, when possible, activates its default library.
 *
 * @param {string} placement - Requested device placement: gpu or cpu.
 * @returns {Promise<void>}
 */
async function registerAndActivateKnowledgeEmbedder(placement = 'gpu') {
  let embedder;
  try {
    embedder = await registerCurrentKnowledgeEmbedder();
  } catch (error) {
    const message = `Registration failed: ${error.message || error}`;
    knowledgeEmbedderStatus.textContent = message;
    throw new Error(message, {cause: error});
  }
  if (!embedder) {
    await restoreKnowledgeEmbedderSelection('Embedder registration stopped; no profile change was committed.');
    return;
  }

  const layers = placement === 'cpu' ? 0 : -1;
  try {
    const activated = await activateDefaultLibraryForEmbedder(embedder.id, layers);
    if (!activated) {
      await restoreKnowledgeEmbedderSelection('Profile activation stopped; the registration was retained.');
      return;
    }
    knowledgeEmbedderStatus.textContent = `Loaded: ${activated.embedder_name} · ${layers === 0 ? 'CPU' : 'GPU'} · ${activated.library_name}`;
    updateKnowledgeModeButtons();
  } catch (error) {
    const failureMessage = `REGISTRATION SUCCEEDED, BUT EMBEDDER LOAD FAILED: ${error.message || error}`;
    try {
      await restoreKnowledgeEmbedderSelection(failureMessage);
      knowledgeEmbedderStatus.textContent = failureMessage
        + (knowledgeEmbedderLoaded ? ' Previous model state is still loaded.' : ' No embedder instance is loaded.');
    } catch (restoreError) {
      knowledgeEmbedderStatus.textContent = `${failureMessage} Backend refresh also failed: ${restoreError.message || restoreError}`;
    }
    throw new Error(failureMessage, {cause: error});
  }
}

/**
 * Permanently unregisters the selected embedder and deletes its profile database.
 * A confirmation is required only when the profile still has linked documents.
 *
 * @returns {Promise<void>}
 */
async function unregisterSelectedKnowledgeEmbedder() {
  const embedderId = String(
    knowledgeEmbedderSelect?.value || knowledgeWizardEmbedder?.value || ''
  ).trim();
  const embedder = knowledgeEmbedders.find(item => item.id === embedderId);
  if (!embedderId || !embedder) throw new Error('Select a registered embedder to unregister.');

  const usage = await knowledgeApi(
    `/api/knowledge/embedders/${encodeURIComponent(embedderId)}/usage`
  );
  if (usage.ingestion_busy) {
    throw new Error('Cannot unregister an embedder while an ingestion job is active or queued.');
  }

  if (usage.requires_confirmation) {
    const libraryLines = (usage.libraries || []).map(item => `  • ${item.name}`).join('\n');
    const confirmed = window.confirm(
      `Permanently unregister ${usage.model_name || embedder.model_name}?

` +
      `This deletes ${usage.deleted_library_count} non-default library/libraries, ${usage.topic_count} topics, ` +
      `${usage.document_count} linked documents, ${usage.index_profile_count} index profiles, ` +
      `${usage.chat_config_count || 0} associated chat configuration(s), ` +
      `${Number(usage.indexed_chunk_count || 0).toLocaleString()} indexed chunks, and the complete ` +
      `embedder vector database (${Number(usage.database_size_bytes || 0).toLocaleString()} bytes).

` +
      (libraryLines ? `Libraries:
${libraryLines}

` : '') +
      `${usage.shared_document_count || 0} document(s) are also referenced by other profiles; ` +
      `their shared document metadata will be retained for those profiles.

` +
      `The GGUF model file and imported PDF/TXT source files will NOT be deleted.

` +
      `${usage.default_library_will_be_reset ? 'The built-in Default Library will be emptied and unassigned, not deleted.\n\n' : ''}` +
      `This database deletion cannot be undone.`
    );
    if (!confirmed) {
      knowledgeEmbedderStatus.textContent = 'Unregister cancelled; the selected model and database were retained.';
      return;
    }
  }

  const result = await runKnowledgeModelOperation(
    'knowledge.embedder.unregister', 'embedder', knowledgeEmbedderStatus,
    ({request}) => request(
      `/api/knowledge/embedders/${encodeURIComponent(embedderId)}/unregister`,
      {method: 'POST', body: JSON.stringify({
        confirm: Boolean(usage.requires_confirmation),
        confirmation_token: usage.requires_confirmation ? usage.confirmation_token : null,
      })}
    )
  );
  if (!result) {
    await refreshKnowledgeStatus();
    knowledgeEmbedderStatus.textContent = 'Unregister stopped before destructive cleanup; the registration and database were retained.';
    return;
  }

  if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = '';
  if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = '';
  setKnowledgeModelPath('embedder', DEFAULT_KNOWLEDGE_EMBEDDER, 'backend');
  await refreshKnowledgeStatus();
  if (result.vector_database_cleanup_pending) {
    knowledgeEmbedderStatus.textContent =
      `Unregistered ${result.model_name}; database is isolated from the registry but disk cleanup is pending: ${result.vector_database_cleanup_error || result.vector_database_cleanup_pending}`;
  } else {
    knowledgeEmbedderStatus.textContent =
      `Unregistered ${result.model_name}. Deleted ${result.deleted_libraries} libraries, ` +
      `${result.deleted_documents} unshared documents and the complete vector database. ` +
      `${result.reset_default_library ? 'The built-in Default Library was reset. ' : ''}` +
      `The GGUF and imported source files were retained.`;
  }
  updateKnowledgeModeButtons();
}


/**
 * Rebuilds the library selector inside the new-library wizard.
 *
 * @returns {void}
 */
function refreshKnowledgeWizardLibraryOptions() {
  if (!knowledgeWizardSource) return;
  const previous = knowledgeWizardSource.value;
  knowledgeWizardSource.replaceChildren(new Option('Start empty', ''));
  for (const library of knowledgeLibraries || []) {
    const label = library.display_name || library.name;
    knowledgeWizardSource.appendChild(new Option(`${label} (${library.document_count || 0} files)`, library.id));
  }
  if ([...knowledgeWizardSource.options].some(option => option.value === previous)) {
    knowledgeWizardSource.value = previous;
  }
}

/**
 * Appends a checkbox row without interpreting source names as HTML.
 *
 * @param {HTMLElement} parent - Container receiving the row.
 * @param {string} type - topic or document.
 * @param {string} id - Database item ID.
 * @param {string} label - Visible item label.
 * @param {number} depth - Tree indentation depth.
 * @returns {void}
 */
function appendKnowledgeWizardItem(parent, type, id, label, depth = 0) {
  const row = document.createElement('label');
  row.className = `knowledge-wizard-item knowledge-wizard-item-${type}`;
  row.style.setProperty('--wizard-depth', String(Math.max(0, depth)));
  const checkbox = document.createElement('input');
  checkbox.type = 'checkbox';
  checkbox.dataset[type === 'topic' ? 'topicId' : 'documentId'] = id;
  const name = document.createElement('span');
  name.textContent = label;
  row.append(checkbox, name);
  parent.appendChild(row);
}

/**
 * Renders a source library tree for independent theme and file selection.
 *
 * @param {Object} tree - Response from the library tree endpoint.
 * @returns {void}
 */
function renderKnowledgeWizardSourceTree(tree) {
  if (!knowledgeWizardSourceTree) return;
  knowledgeWizardSourceTree.replaceChildren();
  const renderTopic = (topic, depth = 0) => {
    appendKnowledgeWizardItem(knowledgeWizardSourceTree, 'topic', topic.id, topic.name, depth);
    for (const document of topic.documents || []) {
      appendKnowledgeWizardItem(
        knowledgeWizardSourceTree, 'document', document.id,
        document.file_name || 'Unnamed document', depth + 1
      );
    }
    for (const child of topic.children || []) renderTopic(child, depth + 1);
  };
  for (const topic of tree.topics || []) renderTopic(topic, 0);
  if ((tree.unassigned_documents || []).length) {
    const heading = document.createElement('div');
    heading.className = 'knowledge-wizard-tree-heading';
    heading.textContent = 'Library root / unassigned files';
    knowledgeWizardSourceTree.appendChild(heading);
    for (const item of tree.unassigned_documents) {
      appendKnowledgeWizardItem(
        knowledgeWizardSourceTree, 'document', item.id,
        item.file_name || 'Unnamed document', 0
      );
    }
  }
  if (!knowledgeWizardSourceTree.children.length) {
    const empty = document.createElement('div');
    empty.className = 'setting-note';
    empty.textContent = 'This library has no themes or files to copy.';
    knowledgeWizardSourceTree.appendChild(empty);
  }
}

/**
 * Loads the selected source library into the wizard selection tree.
 *
 * @returns {Promise<void>}
 */
async function loadKnowledgeWizardSourceTree() {
  const sourceId = knowledgeWizardSource?.value || '';
  if (!sourceId) {
    knowledgeWizardSourceTree.replaceChildren();
    const empty = document.createElement('div');
    empty.className = 'setting-note';
    empty.textContent = 'No source library selected. The new library will start with only the new themes and files you add.';
    knowledgeWizardSourceTree.appendChild(empty);
    return;
  }
  knowledgeWizardStatus.textContent = 'Loading source library themes and files…';
  const tree = await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(sourceId)}/tree`);
  renderKnowledgeWizardSourceTree(tree);
  knowledgeWizardStatus.textContent = `${tree.library?.name || 'Source library'} loaded. Select the themes and files to copy.`;
}

/**
 * Opens a native document/folder picker and imports selected items for the wizard.
 *
 * @param {string} kind - documents or folder.
 * @returns {Promise<void>}
 */
async function addKnowledgeWizardFiles(kind = 'documents') {
  knowledgeWizardStatus.textContent = 'Select PDF/TXT files…';
  const picked = await knowledgeApi(`/api/knowledge/browse?kind=${encodeURIComponent(kind)}`, {
    method: 'POST', body: '{}'
  });
  const paths = Array.isArray(picked.selection) ? picked.selection : (picked.selection ? [picked.selection] : []);
  if (!paths.length) return;
  knowledgeWizardStatus.textContent = 'Copying selected files into the application imports folder…';
  const imported = await knowledgeApi('/api/knowledge/import', {
    method: 'POST', body: JSON.stringify({paths})
  });
  knowledgeWizardNewFilePaths = [...new Set([
    ...knowledgeWizardNewFilePaths,
    ...(imported.paths || []),
  ])];
  renderKnowledgeWizardNewFiles();
  knowledgeWizardStatus.textContent = `Added ${imported.paths?.length || 0} file(s) · ${imported.reused || 0} already imported.`;
}

/**
 * Displays new files queued for the target library.
 *
 * @returns {void}
 */
function renderKnowledgeWizardNewFiles() {
  if (!knowledgeWizardNewFiles) return;
  knowledgeWizardNewFiles.replaceChildren();
  if (!knowledgeWizardNewFilePaths.length) {
    const empty = document.createElement('span');
    empty.className = 'setting-note';
    empty.textContent = 'No new files selected.';
    knowledgeWizardNewFiles.appendChild(empty);
    return;
  }
  knowledgeWizardNewFilePaths.forEach((path, index) => {
    const row = document.createElement('div');
    row.className = 'knowledge-wizard-new-file';
    const name = document.createElement('span');
    name.textContent = String(path).replaceAll('\\', '/').split('/').pop() || path;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'secondary-button knowledge-wizard-remove-file';
    remove.dataset.index = String(index);
    remove.textContent = 'Remove';
    row.append(name, remove);
    knowledgeWizardNewFiles.appendChild(row);
  });
}

/**
 * Opens the selective new-library wizard.
 *
 * @returns {Promise<void>}
 */
async function openKnowledgeLibraryWizard() {
  await refreshKnowledgeStatus();
  refreshKnowledgeWizardLibraryOptions();
  const preferredEmbedder = knowledgeEmbedderSelect?.value
    || knowledgeChatState?.library_id && knowledgeLibraries.find(item => item.id === knowledgeChatState.library_id)?.embedder_id
    || knowledgeEmbedders[0]?.id || '';
  if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = preferredEmbedder;
  const selectedManagerLibrary = knowledgeManagerLibraryId || knowledgeChatState?.library_id || '';
  if (selectedManagerLibrary && [...knowledgeWizardSource.options].some(option => option.value === selectedManagerLibrary)) {
    knowledgeWizardSource.value = selectedManagerLibrary;
  } else {
    knowledgeWizardSource.value = '';
  }
  knowledgeWizardName.value = '';
  knowledgeWizardNewThemes.value = '';
  knowledgeWizardNewFilePaths = [];
  renderKnowledgeWizardNewFiles();
  knowledgeWizardStatus.textContent = '';
  await loadKnowledgeWizardSourceTree();
  knowledgeWizardDialog.showModal();
  knowledgeWizardName.focus();
}

/**
 * Polls all re-embedding jobs created by the wizard until they reach terminal states.
 *
 * @param {string[]} jobIds - Jobs returned by library creation.
 * @returns {Promise<void>}
 */
async function monitorKnowledgeWizardJobs(jobIds) {
  const ids = [...new Set((jobIds || []).filter(Boolean))];
  if (!ids.length) {
    knowledgeWizardStatus.textContent = 'Library created. No files required re-embedding.';
    return;
  }
  let jobs = [];
  do {
    await delay(1000);
    jobs = await Promise.all(ids.map(jobId =>
      knowledgeApi(`/api/knowledge/jobs/${encodeURIComponent(jobId)}`)
    ));
    const finished = jobs.filter(job => KNOWLEDGE_TERMINAL_JOB_STATES.has(job.status)).length;
    const completedFiles = jobs.reduce((total, job) => total + Number(job.completed_items || 0), 0);
    const totalFiles = jobs.reduce((total, job) => total + Number(job.total_items || 0), 0);
    knowledgeWizardStatus.textContent = `Re-embedding copied/new files: ${finished}/${jobs.length} jobs finished · ${completedFiles}/${totalFiles} files processed.`;
    if (jobs.every(job => KNOWLEDGE_TERMINAL_JOB_STATES.has(job.status))) break;
  } while (true);
  const failed = jobs.filter(job => !['completed'].includes(job.status));
  knowledgeWizardStatus.textContent = failed.length
    ? `Library created; ${failed.length} re-embedding job(s) finished with errors or were interrupted. Check the Activity log.`
    : `Library created and re-embedding completed: ${jobs.reduce((sum, job) => sum + Number(job.completed_items || 0), 0)} file(s).`;
  await refreshKnowledgeStatus();
  if (knowledgeManagerLibraryId) await loadKnowledgeManagerTree(knowledgeManagerLibraryId);
}

/**
 * Creates the library from selected source themes/files and newly added content.
 *
 * @param {SubmitEvent} event - Form submit event.
 * @returns {Promise<void>}
 */
async function submitKnowledgeLibraryWizard(event) {
  event.preventDefault();
  const name = String(knowledgeWizardName.value || '').trim();
  const targetEmbedderId = knowledgeWizardEmbedder.value;
  if (!name) {
    knowledgeWizardStatus.textContent = 'Enter a name for the new library.';
    knowledgeWizardName.focus();
    return;
  }
  if (!targetEmbedderId) {
    knowledgeWizardStatus.textContent = 'Register and select a target embedder first.';
    knowledgeWizardEmbedder.focus();
    return;
  }
  const sourceLibraryId = knowledgeWizardSource.value || null;
  const topicIds = [...knowledgeWizardSourceTree.querySelectorAll('input[data-topic-id]:checked')]
    .map(input => input.dataset.topicId);
  const documentIds = [...knowledgeWizardSourceTree.querySelectorAll('input[data-document-id]:checked')]
    .map(input => input.dataset.documentId);
  const newTopicNames = String(knowledgeWizardNewThemes.value || '')
    .split(/\r?\n/).map(value => value.trim()).filter(Boolean);
  knowledgeWizardSubmitButton.disabled = true;
  knowledgeWizardStatus.textContent = 'Creating library and preparing re-embedding jobs…';
  try {
    const result = await knowledgeApi('/api/knowledge/libraries/create-from-selection', {
      method: 'POST',
      body: JSON.stringify({
        name,
        target_embedder_id: targetEmbedderId,
        source_library_id: sourceLibraryId,
        topic_ids: topicIds,
        document_ids: documentIds,
        new_file_paths: knowledgeWizardNewFilePaths,
        new_topic_names: newTopicNames,
      }),
    });
    const created = result.library;
    if (!created?.id) throw new Error('The server did not return the created library.');
    knowledgeManagerLibraryId = created.id;
    await refreshKnowledgeStatus();
    knowledgeManagerLibrarySelect.value = created.id;
    ingestLibrarySelect.value = created.id;
    ingestKnowledgeTree = await knowledgeApi(
      `/api/knowledge/libraries/${encodeURIComponent(created.id)}/tree`
    );
    renderIngestTopicOptions(ingestKnowledgeTree);
    await loadKnowledgeManagerTree(created.id);
    knowledgeWizardStatus.textContent = `Library created: ${created.name}. Re-embedding is starting…`;
    knowledgeJobStatus.textContent = `Created library "${created.name}" · ${created.embedder_name || 'selected embedder'} · `
      + `${result.selected_file_count || 0} file(s) queued for embedding.`;
    await monitorKnowledgeWizardJobs(result.job_ids || []);
  } catch (error) {
    knowledgeWizardStatus.textContent = `Could not create library: ${error.message || error}`;
  } finally {
    knowledgeWizardSubmitButton.disabled = false;
  }
}

/**
 * Selects and immediately activates a registered embedder.
 *
 * If the registered model has no library yet, activation creates or assigns
 * its first library. Registering additional models remains exclusive to the
 * Registered embedder control; Target library selects an existing library.
 *
 * @param {string} selectedId - Registered embedder identity.
 * @returns {void}
 */
function handleKnowledgeEmbedderSelection(selectedId) {
  const selected = knowledgeEmbedders.find(item => item.id === selectedId);
  if (!selected) return;

  if (knowledgeEmbedderSelect) knowledgeEmbedderSelect.value = selectedId;
  if (knowledgeWizardEmbedder) knowledgeWizardEmbedder.value = selectedId;
  setKnowledgeModelPath('embedder', selected.model_path || '', 'profile');
  refreshKnowledgeEmbedderControls();
  selectKnowledgeEmbedderProfile(selected.id);
}

knowledgeEmbedderSelect?.addEventListener('change', () => {
  handleKnowledgeEmbedderSelection(knowledgeEmbedderSelect.value);
});

knowledgeWizardEmbedder?.addEventListener('change', () => {
  handleKnowledgeEmbedderSelection(knowledgeWizardEmbedder.value);
});

document.getElementById('unregister-embedder')?.addEventListener('click', () => {
  unregisterSelectedKnowledgeEmbedder().catch(error => {
    knowledgeEmbedderStatus.textContent = `Could not unregister embedder: ${error.message || error}`;
  });
});

/**
 * Registers the browsed GGUF without activating or loading its native runtime.
 *
 * Registration is metadata + file identity work. Model construction and profile
 * switching are explicit actions owned by LOAD-GPU / Load-CPU. Keeping these
 * lifecycles separate prevents a registration click from unexpectedly holding
 * the embedder operation scope for the duration of a native llama.cpp load.
 *
 * @returns {Promise<Object|null>} Registered embedder, or null when cancelled.
 */
async function registerKnowledgeEmbedderFromBrowse() {
  let embedder;
  try {
    embedder = await registerCurrentKnowledgeEmbedder();
  } catch (error) {
    const message = `Registration failed: ${error.message || error}`;
    knowledgeEmbedderStatus.textContent = message;
    appendKnowledgeActivityLog('error', 'EMBEDDER', message);
    return null;
  }
  if (!embedder) {
    const message = 'Embedder registration stopped. No new registration was committed.';
    knowledgeEmbedderStatus.textContent = message;
    appendKnowledgeActivityLog('warning', 'EMBEDDER', message);
    return null;
  }

  const message = `Registered: ${embedder.model_name} · filename-based identity · Not loaded. `
    + 'Use LOAD-GPU or Load-CPU to activate this embedder.';
  knowledgeEmbedderStatus.textContent = message;
  appendKnowledgeActivityLog('info', 'EMBEDDER', message);
  return embedder;
}

knowledgeRegisterEmbedderButton?.addEventListener('click', () => {
  registerKnowledgeEmbedderFromBrowse().catch(error => {
    const message = `Registration failed unexpectedly: ${error.message || error}`;
    knowledgeEmbedderStatus.textContent = message;
    appendKnowledgeActivityLog('error', 'EMBEDDER', message);
  });
});

document.getElementById('create-knowledge-library')?.addEventListener('click', () => {
  openKnowledgeLibraryWizard().catch(error => {
    knowledgeWizardStatus.textContent = error.message || String(error);
    knowledgeWizardDialog.showModal();
  });
});

knowledgeWizardSource?.addEventListener('change', () => {
  loadKnowledgeWizardSourceTree().catch(error => {
    knowledgeWizardStatus.textContent = `Could not load source library: ${error.message || error}`;
  });
});
knowledgeWizardSourceRefreshButton?.addEventListener('click', () => {
  loadKnowledgeWizardSourceTree().catch(error => {
    knowledgeWizardStatus.textContent = error.message || String(error);
  });
});
knowledgeWizardAddFilesButton?.addEventListener('click', () => {
  addKnowledgeWizardFiles('documents').catch(error => {
    knowledgeWizardStatus.textContent = `Could not add files: ${error.message || error}`;
  });
});
knowledgeWizardAddFolderButton?.addEventListener('click', () => {
  addKnowledgeWizardFiles('folder').catch(error => {
    knowledgeWizardStatus.textContent = `Could not add folder: ${error.message || error}`;
  });
});
knowledgeWizardNewFiles?.addEventListener('click', event => {
  const remove = event.target.closest('[data-index]');
  if (!remove) return;
  const index = Number(remove.dataset.index);
  if (Number.isInteger(index) && index >= 0 && index < knowledgeWizardNewFilePaths.length) {
    knowledgeWizardNewFilePaths.splice(index, 1);
    renderKnowledgeWizardNewFiles();
  }
});
knowledgeWizardForm?.addEventListener('submit', submitKnowledgeLibraryWizard);
knowledgeWizardCancelButton?.addEventListener('click', () => knowledgeWizardDialog.close());
knowledgeWizardCloseButton?.addEventListener('click', () => knowledgeWizardDialog.close());

