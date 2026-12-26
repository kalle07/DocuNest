/**
 * @fileoverview Knowledge selection state, library/topic tree rendering, filtering, and chat settings.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

/**
 * Flattens a nested Knowledge topic tree into a pre-order list.
 *
 * Each topic is included before its descendants, preserving the order supplied
 * by the API. The original topic objects are returned without cloning or mutation.
 *
 * @param {Array<Object>} [topics=[]] - Root topics whose `children` contain nested topics.
 * @returns {Array<Object>} Topics in depth-first, pre-order traversal order.
 */
function flattenKnowledgeTopics(topics = []) {
  return (Array.isArray(topics) ? topics : []).flatMap(topic => [
    topic,
    ...flattenKnowledgeTopics(Array.isArray(topic?.children) ? topic.children : []),
  ]);
}

/**
 * Returns all ready embedding profiles associated with the document.
 *
 * @param {Object} docInfo - Document metadata record.
 * @returns {*} Result of the operation.
 */
function readyKnowledgeProfiles(docInfo) {
  return (docInfo.index_profiles || []).filter(
    profile => profile.index_status === 'ready' && profile.active_index_version,
  );
}

/**
 * Builds the display label for a Knowledge document row.
 *
 * @param {Object} docInfo - Document metadata record.
 * @returns {*} Result of the operation.
 */
function knowledgeDocumentLabel(docInfo) {
  const rawName = String(docInfo.file_name || 'Document');
  const dot = rawName.lastIndexOf('.');
  return dot > 0 ? rawName.slice(0, dot) : rawName;
}

/**
 * Builds a stable selection key from a document and embedding profile.
 *
 * @param {string} documentId - Document Id passed to this operation.
 * @param {Object} profile - Embedding profile record.
 * @returns {string} Result of the operation.
 */
function knowledgeProfileSelectionId(documentId, profile) {
  return `${documentId}|||${knowledgeProfileKey(profile)}`;
}

// Resolve the same global document/profile selection that the retrieval backend
// uses. This keeps duplicate placements and collapsed descendants consistent.
/**
 * Builds lookup indexes for inherited topic and document selections.
 *
 * @param {Object} tree - Knowledge tree data structure.
 * @returns {*} Result of the operation.
 */
function buildKnowledgeSelectionIndex(tree) {
  const selection = new Map((knowledgeChatState?.selection || []).map(item => [
    `${item.item_type}:${item.item_id}`, Boolean(item.selected),
  ]));
  const profileOverrides = new Map((knowledgeChatState?.profiles || []).map(item => [
    knowledgeProfileSelectionId(item.document_id, item), Boolean(item.selected),
  ]));
  const topicParents = new Map();
  const documents = new Map();
  const documentTopics = new Map();

  function visitTopic(topic) {
    topicParents.set(topic.id, topic.parent_topic_id || null);
    for (const docInfo of topic.documents || []) {
      documents.set(docInfo.id, docInfo);
      if (!documentTopics.has(docInfo.id)) documentTopics.set(docInfo.id, new Set());
      documentTopics.get(docInfo.id).add(topic.id);
    }
    for (const child of topic.children || []) visitTopic(child);
  }
  for (const topic of tree?.topics || []) visitTopic(topic);
  for (const docInfo of tree?.unassigned_documents || []) documents.set(docInfo.id, docInfo);

  function isDocumentSelected(documentId) {
    const explicitDocument = selection.get(`document:${documentId}`);
    if (explicitDocument !== undefined) return explicitDocument;

    const topicStates = [];
    for (const topicId of documentTopics.get(documentId) || []) {
      let current = topicId;
      let depth = 0;
      while (current) {
        const state = selection.get(`topic:${current}`);
        if (state !== undefined) topicStates.push({depth, state});
        current = topicParents.get(current) || null;
        depth += 1;
      }
    }
    if (!topicStates.length) return false;
    const nearestDepth = Math.min(...topicStates.map(item => item.depth));
    return topicStates.some(item => item.depth === nearestDepth && item.state);
  }

  function isProfileSelected(docInfo, profile) {
    const key = knowledgeProfileSelectionId(docInfo.id, profile);
    return profileOverrides.has(key) ? profileOverrides.get(key) : isDocumentSelected(docInfo.id);
  }

  const entries = new Map();
  const entriesByDocument = new Map();
  for (const docInfo of documents.values()) {
    const profiles = readyKnowledgeProfiles(docInfo);
    if (profiles.length) {
      for (const profile of profiles) {
        const id = knowledgeProfileSelectionId(docInfo.id, profile);
        const entry = {
          id, document_id: docInfo.id, docInfo, profile,
          selected: isProfileSelected(docInfo, profile),
        };
        entries.set(id, entry);
        if (!entriesByDocument.has(docInfo.id)) entriesByDocument.set(docInfo.id, []);
        entriesByDocument.get(docInfo.id).push(entry);
      }
    } else {
      const id = `${docInfo.id}|||__document__`;
      const entry = {
        id, document_id: docInfo.id, docInfo, profile: null,
        selected: isDocumentSelected(docInfo.id),
      };
      entries.set(id, entry);
      entriesByDocument.set(docInfo.id, [entry]);
    }
  }

  function inheritedTopicSelection(topicId) {
    let current = topicId;
    while (current) {
      const state = selection.get(`topic:${current}`);
      if (state !== undefined) return state;
      current = topicParents.get(current) || null;
    }
    return false;
  }

  const topicSummaryCache = new Map();
  function topicSummary(topic) {
    if (topicSummaryCache.has(topic.id)) return topicSummaryCache.get(topic.id);
    const summary = {total: 0, selected: 0, inheritedSelected: inheritedTopicSelection(topic.id)};
    // Count rendered placements, not just unique document IDs. The same shared
    // document may appear under more than one topic, but its profile state is
    // still global and identical in every placement.
    for (const docInfo of topic.documents || []) {
      const docEntries = entriesByDocument.get(docInfo.id) || [];
      summary.total += docEntries.length;
      summary.selected += docEntries.filter(item => item.selected).length;
    }
    for (const child of topic.children || []) {
      const childSummary = topicSummary(child);
      summary.total += childSummary.total;
      summary.selected += childSummary.selected;
    }
    // An empty leaf topic is still a selectable item. Count it as one unit so
    // parent states correctly become mixed when only some empty subtopics are
    // selected, even when the entire branch is collapsed.
    if (summary.total === 0) {
      summary.total = 1;
      summary.selected = summary.inheritedSelected ? 1 : 0;
    }
    topicSummaryCache.set(topic.id, summary);
    return summary;
  }

  const selectedCount = [...entries.values()].filter(item => item.selected).length;
  return {
    entries,
    documents,
    isDocumentSelected,
    isProfileSelected,
    topicSummary,
    summary: {total: entries.size, selected: selectedCount},
  };
}

/**
 * Sends a request to the Knowledge API and parses its response.
 *
 * @param {string} url - Url passed to this operation.
 * @param {Object} [options] - Optional configuration values.
 * @returns {Promise<Object>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function knowledgeApi(url, options = {}) {
  const response = await fetch(url, {
    cache: 'no-store',
    ...options,
    headers: {'Content-Type': 'application/json', ...(options.headers || {})}
  });
  return readApiJson(response, `Knowledge request failed (${response.status}).`);
}

/**
 * Persists the active chat Knowledge library and document selections.
 *
 * @param {Object} [options] - Optional configuration values.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function saveKnowledgeChatSettings({strict = false} = {}) {
  if (!knowledgeChatState) return;
  // Capture the owner before queueing. Chat navigation can happen while an
  // earlier save is waiting behind knowledgeSaveChain; using the live
  // sessionId inside that callback would apply the old snapshot to the new chat.
  const targetChatId = sessionId;
  const snapshot = JSON.parse(JSON.stringify(knowledgeChatState));
  // A fast library switch can leave an older profile snapshot queued behind
  // the latest library ID. Persist only profiles actually exposed by the
  // currently loaded library tree; foreign profiles are never submitted.
  const treeLibraryId = knowledgeTree?.library?.id;
  if (treeLibraryId === snapshot.library_id) {
    const validProfileKeys = new Set();
    const collectProfiles = topic => {
      for (const doc of topic.documents || []) {
        for (const profile of readyKnowledgeProfiles(doc)) {
          validProfileKeys.add(`${doc.id}|||${knowledgeProfileKey(profile)}`);
        }
      }
      for (const child of topic.children || []) collectProfiles(child);
    };
    for (const topic of knowledgeTree.topics || []) collectProfiles(topic);
    for (const doc of knowledgeTree.unassigned_documents || []) {
      for (const profile of readyKnowledgeProfiles(doc)) {
        validProfileKeys.add(`${doc.id}|||${knowledgeProfileKey(profile)}`);
      }
    }
    snapshot.profiles = (snapshot.profiles || []).filter(profile =>
      validProfileKeys.has(`${profile.document_id}|||${knowledgeProfileKey(profile)}`)
    );
  } else {
    snapshot.profiles = [];
  }
  // Recover the chain after a failed save so one transient API error cannot
  // permanently prevent later checkbox/settings changes from being persisted.
  const operation = knowledgeSaveChain.catch(() => {}).then(async () => {
    const saved = await knowledgeApi(`/api/knowledge/chat/${encodeURIComponent(targetChatId)}`, {
      method: 'PUT', body: JSON.stringify(snapshot)
    });
    if (targetChatId === sessionId && knowledgeChatState) {
      knowledgeChatState.enabled_document_count = Number(saved.enabled_document_count || 0);
      knowledgeChatState.plagiarism_enabled = Boolean(saved.plagiarism_enabled);
      knowledgeChatState.plagiarism_max_distance = Number(saved.plagiarism_max_distance ?? 0.20);
      knowledgeChatState.plagiarism_min_reranker_score = Number(saved.plagiarism_min_reranker_score ?? 0.0);
      syncKnowledgePlagiarismControls();
    }
    const ignoredForeign = Number(saved.ignored_foreign_profiles || 0);
    const ignoredUnready = Number(saved.ignored_unready_profiles || 0);
    if (ignoredForeign || ignoredUnready) {
      const notices = [];
      if (ignoredForeign) notices.push(`${ignoredForeign} profile(s) from another embedder`);
      if (ignoredUnready) notices.push(`${ignoredUnready} profile(s) not currently ready in this library`);
      knowledgeJobStatus.textContent = `Knowledge settings saved. Ignored stale selections: ${notices.join('; ')}. Refresh the tree or re-embed those files.`;
    }
  });
  knowledgeSaveChain = operation.then(
    () => { knowledgeSaveError = null; },
    error => {
      knowledgeSaveError = error;
      knowledgeJobStatus.textContent = `Could not save chat knowledge settings: ${error.message}`;
    }
  );
  await knowledgeSaveChain;
  if (strict && knowledgeSaveError) {
    throw new Error(`Knowledge settings could not be saved; retrieval was not started: ${knowledgeSaveError.message}`);
  }
}

// Library Management checkboxes control the active chat's retrieval selection.
// If the manager is browsing another library, switch the chat's retrieval
// scope only when the user actually changes a checkbox or bulk selection.
/**
 * Ensures the management tree uses the active chat library before selection changes.
 *
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function ensureKnowledgeManagerSelectionLibrary() {
  const targetLibraryId = knowledgeManagerLibraryId;
  if (!knowledgeChatState || !targetLibraryId) {
    throw new Error('Open a chat before selecting knowledge profiles.');
  }
  if (knowledgeChatState.library_id === targetLibraryId) return false;

  // Manager checkbox/bulk-selection actions can implicitly change the chat's
  // retrieval library. Activate it first so its assigned embedder and isolated
  // vector database are loaded before persisting new retrieval selections.
  const activated = await knowledgeApi(
    `/api/knowledge/libraries/${encodeURIComponent(targetLibraryId)}/activate`,
    {method: 'POST', body: JSON.stringify({n_gpu_layers: null})}
  );
  knowledgeChatState.library_id = targetLibraryId;
  knowledgeChatState.selection = [];
  knowledgeChatState.profiles = [];
  if (knowledgeLibrarySelect) knowledgeLibrarySelect.value = targetLibraryId;
  if (activated.embedder_id && knowledgeEmbedderSelect) {
    knowledgeEmbedderSelect.value = activated.embedder_id;
    if (typeof refreshKnowledgeEmbedderControls === 'function') {
      refreshKnowledgeEmbedderControls({active_embedder_id: activated.embedder_id});
    }
  }
  knowledgeEmbedderLoaded = true;
  updateKnowledgeModeButtons();
  await saveKnowledgeChatSettings({strict: true});
  await loadKnowledgeTree(targetLibraryId);
  await refreshKnowledgeStatus();

  const libraryName = knowledgeLibraries.find(item => item.id === targetLibraryId)?.name || targetLibraryId;
  knowledgeJobStatus.textContent = `Active chat library changed to "${libraryName}" · embedder ${activated.embedder_name || 'registered model'}. Previous library selections were cleared.`;
  return true;
}

/**
 * Updates a selected Knowledge document or topic entry.
 *
 * @param {string} kind - Type of item or operation, such as chat, folder, embedder, or reranker.
 * @param {string} id - Identifier of the target field or record.
 * @param {boolean} selected - Whether the item should be selected.
 * @returns {void} No value.
 */
function setKnowledgeSelection(kind, id, selected) {
  const key = `${kind}:${id}`;
  const current = knowledgeChatState.selection || [];
  const filtered = current.filter(item => `${item.item_type}:${item.item_id}` !== key);
  filtered.push({item_type: kind, item_id: id, selected: Boolean(selected)});
  knowledgeChatState.selection = filtered;
  renderKnowledgeTree();
  saveKnowledgeChatSettings();
}

/**
 * Builds a stable key for an embedding profile.
 *
 * @param {Object} profile - Embedding profile record.
 * @returns {string} Result of the operation.
 */
function knowledgeProfileKey(profile) {
  return `${profile.embedding_model || ''}|||${profile.chunker_version || ''}`;
}

/**
 * Updates the embedding-profile selection for a document.
 *
 * @param {Object} docInfo - Document metadata record.
 * @param {Object[]} readyProfiles - Embedding profiles that are ready for the selected document.
 * @param {Object} changedProfile - Embedding profile whose selection changed.
 * @param {boolean} selected - Whether the item should be selected.
 * @param {Object} selectionIndex - Precomputed lookup maps for the current selection tree.
 * @returns {void} No value.
 */
function setKnowledgeProfileSelection(docInfo, readyProfiles, changedProfile, selected, selectionIndex) {
  const current = (knowledgeChatState.profiles || []).filter(item => item.document_id === docInfo.id);
  const currentByKey = new Map(current.map(item => [knowledgeProfileKey(item), Boolean(item.selected)]));
  const next = readyProfiles.map(profile => ({
    document_id: docInfo.id,
    embedding_model: profile.embedding_model,
    chunker_version: profile.chunker_version,
    selected: knowledgeProfileKey(profile) === knowledgeProfileKey(changedProfile)
      ? Boolean(selected)
      : (currentByKey.has(knowledgeProfileKey(profile))
        ? currentByKey.get(knowledgeProfileKey(profile))
        : selectionIndex.isProfileSelected(docInfo, profile)),
  }));
  knowledgeChatState.profiles = [
    ...(knowledgeChatState.profiles || []).filter(item => item.document_id !== docInfo.id),
    ...next,
  ];
  renderKnowledgeTree();
  saveKnowledgeChatSettings();
}

/**
 * Collects selectable documents and topics contained by a topic subtree.
 *
 * @param {Object} topic - Knowledge topic record.
 * @param {Object} treeIndex - Precomputed indexes for the Knowledge tree.
 * @returns {*} Result of the operation.
 */
function knowledgeSubtreeTargets(topic, treeIndex) {
  const topicIds = new Set();
  const documentIds = new Set();
  function walk(current) {
    topicIds.add(current.id);
    for (const docInfo of current.documents || []) documentIds.add(docInfo.id);
    for (const child of current.children || []) walk(child);
  }
  walk(topic);
  const targets = [];
  for (const documentId of documentIds) {
    const docInfo = treeIndex.documents.get(documentId);
    if (!docInfo) continue;
    const profiles = readyKnowledgeProfiles(docInfo);
    if (profiles.length) {
      profiles.forEach(profile => targets.push({document_id: documentId, profile}));
    } else {
      targets.push({document_id: documentId, profile: null});
    }
  }
  return {topicIds, documentIds, targets};
}

/**
 * Applies a selection state to a topic and its descendants.
 *
 * @param {Object} topic - Knowledge topic record.
 * @param {Object} tree - Knowledge tree data structure.
 * @param {boolean} selected - Whether the item should be selected.
 * @returns {void} No value.
 */
function setKnowledgeTopicSubtreeSelection(topic, tree, selected) {
  const treeIndex = buildKnowledgeSelectionIndex(tree);
  const {topicIds, documentIds, targets} = knowledgeSubtreeTargets(topic, treeIndex);
  const currentSelection = knowledgeChatState.selection || [];
  // The clicked topic becomes the inherited state for future files. Descendant
  // topic overrides are cleared and every existing descendant profile is set
  // explicitly so mixed child/profile states cannot contradict the parent.
  knowledgeChatState.selection = [
    ...currentSelection.filter(item =>
      !(item.item_type === 'topic' && topicIds.has(item.item_id)) &&
      !(item.item_type === 'document' && documentIds.has(item.item_id)),
    ),
    {item_type: 'topic', item_id: topic.id, selected: Boolean(selected)},
  ];
  const nextProfiles = (knowledgeChatState.profiles || []).filter(item => !documentIds.has(item.document_id));
  for (const target of targets) {
    if (target.profile) {
      nextProfiles.push({
        document_id: target.document_id,
        embedding_model: target.profile.embedding_model,
        chunker_version: target.profile.chunker_version,
        selected: Boolean(selected),
      });
    } else {
      knowledgeChatState.selection.push({
        item_type: 'document', item_id: target.document_id, selected: Boolean(selected),
      });
    }
  }
  knowledgeChatState.profiles = nextProfiles;
  renderKnowledgeTree();
  saveKnowledgeChatSettings();
}

/**
 * Checks whether a document name matches the active text filter.
 *
 * @param {Object} docInfo - Document metadata record.
 * @param {string} query - Search or filter text.
 * @returns {*} Result of the operation.
 */
function knowledgeDocumentNameMatchesFilter(docInfo, query) {
  const normalized = String(query || '').toLocaleLowerCase();
  return `${docInfo.file_name || ''} ${knowledgeDocumentLabel(docInfo)}`.toLocaleLowerCase().includes(normalized);
}

/**
 * Checks whether a document or its metadata matches the active filter.
 *
 * @param {Object} docInfo - Document metadata record.
 * @param {string} query - Search or filter text.
 * @returns {*} Result of the operation.
 */
function knowledgeDocumentMatchesFilter(docInfo, query) {
  if (!query) return {matches: true, profiles: readyKnowledgeProfiles(docInfo)};
  const normalized = query.toLocaleLowerCase();
  if (knowledgeDocumentNameMatchesFilter(docInfo, normalized)) {
    return {matches: true, profiles: readyKnowledgeProfiles(docInfo)};
  }
  const matchingProfiles = readyKnowledgeProfiles(docInfo).filter(profile =>
    `${profile.chunk_size} ${profile.chunk_overlap} ${profile.chunk_count || 0} ${profile.embedding_model || ''} ${profile.chunker_version || ''}`
      .toLocaleLowerCase().includes(normalized),
  );
  return {matches: matchingProfiles.length > 0, profiles: matchingProfiles};
}

/**
 * Checks whether a topic or its descendants match the active filter.
 *
 * @param {Object} topic - Knowledge topic record.
 * @param {string} query - Search or filter text.
 * @returns {*} Result of the operation.
 */
function knowledgeTopicMatchesFilter(topic, query) {
  if (!query || topic.name.toLocaleLowerCase().includes(query.toLocaleLowerCase())) return true;
  return (topic.documents || []).some(docInfo => knowledgeDocumentMatchesFilter(docInfo, query).matches) ||
    (topic.children || []).some(child => knowledgeTopicMatchesFilter(child, query));
}

/**
 * Collects Knowledge documents and topics matching the current filter.
 *
 * @param {Object} tree - Knowledge tree data structure.
 * @param {string} query - Search or filter text.
 * @returns {*} Result of the operation.
 */
function collectFilteredKnowledgeTargets(tree, query) {
  const targets = new Map();
  const normalized = String(query || '').trim().toLocaleLowerCase();
  if (!normalized) return [];
  function addDocument(docInfo, includeWholeDocument) {
    const match = knowledgeDocumentMatchesFilter(docInfo, normalized);
    if (!includeWholeDocument && !match.matches) return;
    const profiles = includeWholeDocument
      ? readyKnowledgeProfiles(docInfo)
      : match.profiles;
    if (profiles.length) {
      for (const profile of profiles) {
        targets.set(knowledgeProfileSelectionId(docInfo.id, profile), {document_id: docInfo.id, profile});
      }
    } else if (includeWholeDocument || knowledgeDocumentNameMatchesFilter(docInfo, normalized)) {
      targets.set(`${docInfo.id}|||__document__`, {document_id: docInfo.id, profile: null});
    }
  }
  function walk(topic, inheritedMatch = false) {
    const ownMatch = inheritedMatch || topic.name.toLocaleLowerCase().includes(normalized);
    for (const docInfo of topic.documents || []) addDocument(docInfo, ownMatch);
    for (const child of topic.children || []) {
      if (ownMatch || knowledgeTopicMatchesFilter(child, normalized)) walk(child, ownMatch);
    }
  }
  for (const topic of tree?.topics || []) {
    if (knowledgeTopicMatchesFilter(topic, normalized)) walk(topic);
  }
  for (const docInfo of tree?.unassigned_documents || []) addDocument(docInfo, false);
  return [...targets.values()];
}

/**
 * Collects all selectable documents and topics from the Knowledge tree.
 *
 * @param {Object} tree - Knowledge tree data structure.
 * @returns {*} Result of the operation.
 */
function collectAllKnowledgeTargets(tree) {
  const index = buildKnowledgeSelectionIndex(tree);
  return [...index.entries.values()].map(item => ({
    document_id: item.document_id,
    profile: item.profile,
  }));
}

/**
 * Applies a selected/unselected state to a list of Knowledge targets.
 *
 * @param {Array<*>} targets - Targets passed to this operation.
 * @param {boolean} selected - Whether the item should be selected.
 * @returns {void} No value.
 */
function applyKnowledgeSelectionTargets(targets, selected) {
  const profileMap = new Map((knowledgeChatState.profiles || []).map(item => [
    knowledgeProfileSelectionId(item.document_id, item), {...item},
  ]));
  const selectionMap = new Map((knowledgeChatState.selection || []).map(item => [
    `${item.item_type}:${item.item_id}`, {...item},
  ]));
  for (const target of targets) {
    if (target.profile) {
      const profile = target.profile;
      const id = knowledgeProfileSelectionId(target.document_id, profile);
      profileMap.set(id, {
        document_id: target.document_id,
        embedding_model: profile.embedding_model,
        chunker_version: profile.chunker_version,
        selected: Boolean(selected),
      });
    } else {
      selectionMap.set(`document:${target.document_id}`, {
        item_type: 'document', item_id: target.document_id, selected: Boolean(selected),
      });
    }
  }
  knowledgeChatState.profiles = [...profileMap.values()];
  knowledgeChatState.selection = [...selectionMap.values()];
}

/**
 * Applies a bulk selection operation to the filtered or complete Knowledge tree.
 *
 * @param {Object} tree - Knowledge tree data structure.
 * @param {string} mode - Requested operation mode.
 * @param {string} [query] - Search or filter text.
 * @returns {void} No value.
 */
function applyKnowledgeTreeBulkSelection(tree, mode, query = '') {
  if (!knowledgeChatState) return;
  if (tree?._knowledgeManagerScopeTopicId && (mode === 'all' || mode === 'none')) {
    const scopedTopic = (tree.topics || [])[0];
    if (scopedTopic) {
      // All/Clear all in a topic-scoped management view must not overwrite
      // selections belonging to sibling topics or unassigned library files.
      setKnowledgeTopicSubtreeSelection(scopedTopic, tree, mode === 'all');
      return;
    }
  }
  if (mode === 'all') {
    knowledgeChatState.selection = flattenKnowledgeTopics(tree.topics || []).map(topic => ({
      item_type: 'topic', item_id: topic.id, selected: true,
    }));
    knowledgeChatState.profiles = [];
    applyKnowledgeSelectionTargets(collectAllKnowledgeTargets(tree), true);
  } else if (mode === 'none') {
    knowledgeChatState.selection = [];
    knowledgeChatState.profiles = [];
  } else {
    const targets = collectFilteredKnowledgeTargets(tree, query);
    applyKnowledgeSelectionTargets(targets, mode === 'filtered');
  }
  renderKnowledgeTree();
  saveKnowledgeChatSettings();
}

/**
 * Creates and appends one document row to a Knowledge tree.
 *
 * @param {HTMLElement} parent - Parent DOM element or hierarchy node.
 * @param {Object} docInfo - Document metadata record.
 * @param {string} sourceTopicId - Current topic identifier for the moved item.
 * @param {boolean} allowChatSelection - Allow Chat Selection passed to this operation.
 * @param {Object} selectionIndex - Precomputed lookup maps for the current selection tree.
 * @param {Object} [profile] - Embedding profile record.
 * @param {boolean} [showRemoveAction] - Whether the document row should include a remove action.
 * @param {string} [treeKey] - Tree Key passed to this operation.
 * @returns {void} No value.
 */
function appendKnowledgeDocumentRow(
  parent, docInfo, sourceTopicId, allowChatSelection, selectionIndex,
  profile = null, showRemoveAction = true, treeKey = 'chat',
) {
  const row = document.createElement('div');
  row.className = 'knowledge-tree-document-row';
  row.draggable = true;
  row.dataset.knowledgeDragKind = 'document';
  row.dataset.knowledgeDragId = docInfo.id;
  row.dataset.knowledgeSourceTopic = sourceTopicId || '';
  row.dataset.knowledgeDropDocumentId = docInfo.id;
  row.dataset.profileSelectionId = profile ? knowledgeProfileSelectionId(docInfo.id, profile) : '';

  const check = document.createElement('input');
  check.type = 'checkbox';
  check.setAttribute('aria-label', profile
    ? `Select ${knowledgeDocumentLabel(docInfo)}, ${profile.chunk_size} chunk size, ${profile.chunk_overlap} overlap`
    : `Select ${knowledgeDocumentLabel(docInfo)}`);
  if (profile) {
    check.checked = selectionIndex.isProfileSelected(docInfo, profile);
    check.disabled = !allowChatSelection;
    check.title = treeKey === 'manager' && knowledgeChatState?.library_id !== knowledgeManagerLibraryId
      ? `Select this profile; the active chat will switch to ${knowledgeLibraries.find(item => item.id === knowledgeManagerLibraryId)?.name || 'this library'}`
      : `Include ${profile.chunk_size} / ${profile.chunk_overlap} embedding profile in the active chat`;
    if (allowChatSelection) {
      check.addEventListener('change', async () => {
        try {
          const switched = treeKey === 'manager' && await ensureKnowledgeManagerSelectionLibrary();
          const currentIndex = switched ? buildKnowledgeSelectionIndex(knowledgeManagerTree) : selectionIndex;
          setKnowledgeProfileSelection(
            docInfo,
            readyKnowledgeProfiles(docInfo),
            profile,
            check.checked,
            currentIndex,
          );
        } catch (error) {
          knowledgeJobStatus.textContent = error.message || String(error);
          renderKnowledgeTree();
        }
      });
    }
  } else {
    check.checked = selectionIndex.isDocumentSelected(docInfo.id);
    check.disabled = !allowChatSelection;
    check.title = treeKey === 'manager' && knowledgeChatState?.library_id !== knowledgeManagerLibraryId
      ? `Select this document; the active chat will switch to ${knowledgeLibraries.find(item => item.id === knowledgeManagerLibraryId)?.name || 'this library'}`
      : 'Include this document in the active chat';
    if (allowChatSelection) {
      check.addEventListener('change', async () => {
        try {
          if (treeKey === 'manager') await ensureKnowledgeManagerSelectionLibrary();
          setKnowledgeSelection('document', docInfo.id, check.checked);
        } catch (error) {
          knowledgeJobStatus.textContent = error.message || String(error);
          renderKnowledgeTree();
        }
      });
    }
  }

  const displayName = knowledgeDocumentLabel(docInfo);
  const sourceType = String(docInfo.source_type || displayName.split('.').pop() || '').toLowerCase();
  const isPdf = sourceType === 'pdf';

  const typeIcon = document.createElement('img');
  typeIcon.className = `knowledge-document-type-icon ${isPdf ? 'is-pdf' : 'is-text'}`;
  typeIcon.src = isPdf ? '/static/icons/file-pdf.png' : '/static/icons/file-text.svg';
  typeIcon.alt = '';
  typeIcon.setAttribute('aria-hidden', 'true');
  typeIcon.title = isPdf ? 'PDF document' : 'Text document';

  const name = document.createElement('span');
  name.className = 'document-name';
  name.textContent = displayName;
  name.title = displayName;

  const status = document.createElement('span');
  status.className = 'knowledge-document-status';
  status.textContent = profile
    ? `${profile.chunk_size} / ${profile.chunk_overlap} · ${profile.chunk_count || 0} chunks`
    : (docInfo.index_status === 'ready' ? `${docInfo.chunk_count || 0} chunks` : (docInfo.index_status || 'pending'));
  if (profile) {
    status.title = `${profile.embedding_model || 'Embedding model'} · ${profile.chunk_size} character chunks · ${profile.chunk_overlap} character overlap`;
  }

  const actions = document.createElement('span');
  actions.className = 'knowledge-tree-document-actions';

  // A document may render once per embedding profile. Keep file actions on its
  // primary row only so the same physical mirror file is not shown repeatedly.
  if (showRemoveAction) {
    const readyProfiles = readyKnowledgeProfiles(docInfo);
    if (allowChatSelection) {
      const attachment = typeof getChatAttachmentState === 'function'
        ? getChatAttachmentState()
        : null;
      const isThisChatAttachment = attachment?.source_kind === 'knowledge_library'
        && String(attachment.source_document_id || '') === String(docInfo.id);
      const isPinned = isThisChatAttachment && attachment.mode === 'pinned';
      const isAttached = isThisChatAttachment && !isPinned;
      const managerLibraryMatchesChat = treeKey !== 'manager'
        || !knowledgeManagerLibraryId
        || knowledgeManagerLibraryId === knowledgeChatState?.library_id;
      const canPin = readyProfiles.length > 0 && managerLibraryMatchesChat;
      const pin = document.createElement('button');
      pin.type = 'button';
      pin.className = `knowledge-document-pin${isPinned ? ' is-pinned' : ''}${isAttached ? ' is-attached' : ''}`;
      pin.disabled = !canPin;
      pin.title = !managerLibraryMatchesChat
        ? 'Switch Library Management to the Knowledge Library selected for this chat to pin this document.'
        : !canPin
          ? 'Embed this document in the Knowledge Library before pinning it to a chat.'
          : isPinned
          ? 'Full document text is pinned to this chat. Click to remove the chat snapshot.'
          : isAttached && attachment.mode === 'embedded'
            ? 'This document is temporarily embedded for this chat. Click to try pinning the full text.'
            : isAttached
              ? 'This document is pending a context decision. Click to retry full-text pinning.'
              : 'Pin the complete extracted document text to this chat if it fits; otherwise choose context expansion or temporary embedding.';
      pin.setAttribute('aria-label', isPinned
        ? `Unpin ${displayName} from this chat`
        : `Pin ${displayName} full text to this chat`);
      pin.setAttribute('aria-pressed', String(isPinned));
      pin.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M16 3 21 8l-4 1-4 4 3 3-1 1-4-3-4 4-1-1 4-4-3-4 1-1 3 3 4-4z"/><path d="m4 20 5-5"/></svg>';
      pin.addEventListener('click', async event => {
        event.preventDefault();
        event.stopPropagation();
        try {
          if (typeof attachKnowledgeDocumentToChat !== 'function') {
            throw new Error('Chat attachment controls are not ready. Refresh InvenLens and try again.');
          }
          await attachKnowledgeDocumentToChat(docInfo.id, displayName);
          renderKnowledgeTree();
        } catch (error) {
          knowledgeJobStatus.textContent = error.message || String(error);
          renderKnowledgeTree();
        }
      });
      actions.appendChild(pin);
    }

    const openSource = document.createElement('a');
    openSource.className = 'knowledge-document-open-link';
    openSource.href = `/api/knowledge/documents/${encodeURIComponent(docInfo.id)}/open?kind=source`;
    openSource.target = '_blank';
    openSource.rel = 'noopener noreferrer';
    openSource.title = isPdf ? 'Open original PDF in a new tab' : 'Open TXT in a new tab';
    openSource.setAttribute('aria-label', isPdf ? `Open PDF ${displayName}` : `Open TXT ${displayName}`);
    const openSourceIcon = document.createElement('img');
    openSourceIcon.src = '/static/icons/external-link.svg';
    openSourceIcon.alt = '';
    openSourceIcon.setAttribute('aria-hidden', 'true');
    openSource.appendChild(openSourceIcon);
    actions.appendChild(openSource);

    if (isPdf) {
      const parsedTxtReady = String(docInfo.parse_status || '').toLowerCase() === 'ready';
      if (parsedTxtReady) {
        const openParsedTxt = document.createElement('a');
        openParsedTxt.className = 'knowledge-document-open-link knowledge-document-open-parsed';
        openParsedTxt.href = `/api/knowledge/documents/${encodeURIComponent(docInfo.id)}/open?kind=parsed_txt`;
        openParsedTxt.target = '_blank';
        openParsedTxt.rel = 'noopener noreferrer';
        openParsedTxt.title = 'Open parsed TXT in a new tab';
        openParsedTxt.setAttribute('aria-label', `Open parsed TXT for ${displayName}`);
        const parsedTxtIcon = document.createElement('img');
        parsedTxtIcon.src = '/static/icons/file-text.svg';
        parsedTxtIcon.alt = '';
        parsedTxtIcon.setAttribute('aria-hidden', 'true');
        openParsedTxt.appendChild(parsedTxtIcon);
        actions.appendChild(openParsedTxt);
      } else {
        const parsedTxtUnavailable = document.createElement('button');
        parsedTxtUnavailable.type = 'button';
        parsedTxtUnavailable.className = 'knowledge-document-open-link is-unavailable';
        parsedTxtUnavailable.disabled = true;
        parsedTxtUnavailable.title = 'Parsed TXT is not available yet. Parse this PDF first.';
        parsedTxtUnavailable.setAttribute('aria-label', `Parsed TXT not available for ${displayName}`);
        const parsedTxtIcon = document.createElement('img');
        parsedTxtIcon.src = '/static/icons/file-text.svg';
        parsedTxtIcon.alt = '';
        parsedTxtIcon.setAttribute('aria-hidden', 'true');
        parsedTxtUnavailable.appendChild(parsedTxtIcon);
        actions.appendChild(parsedTxtUnavailable);
      }
    }

    // Document removal belongs exclusively to Library Management. The chat
    // sidebar remains a selection/navigation surface, not a deletion surface.
    if (treeKey === 'manager') {
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.textContent = '×';
      remove.title = 'Remove file from this topic/library';
      remove.setAttribute('aria-label', `Remove ${displayName}`);
      remove.dataset.knowledgeAction = 'delete-document';
      remove.dataset.documentId = docInfo.id;
      remove.dataset.sourceTopicId = sourceTopicId || '';
      remove.dataset.removeRootReference = docInfo.is_root_reference ? 'true' : 'false';
      actions.appendChild(remove);
    }
  }
  row.append(check, typeIcon, name, status, actions);
  parent.appendChild(row);
}

/**
 * Creates and appends a document node with its profile-selection controls.
 *
 * @param {HTMLElement} parent - Parent DOM element or hierarchy node.
 * @param {Object} docInfo - Document metadata record.
 * @param {string} sourceTopicId - Current topic identifier for the moved item.
 * @param {boolean} allowChatSelection - Allow Chat Selection passed to this operation.
 * @param {Object} selectionIndex - Precomputed lookup maps for the current selection tree.
 * @param {string} [filterQuery] - Filter Query passed to this operation.
 * @param {boolean} [includeWholeDocument] - Include Whole Document passed to this operation.
 * @param {string} [treeKey] - Tree Key passed to this operation.
 * @returns {void} No value.
 */
function appendKnowledgeDocument(
  parent, docInfo, sourceTopicId, allowChatSelection, selectionIndex, filterQuery = '', includeWholeDocument = false,
  treeKey = 'chat',
) {
  const match = knowledgeDocumentMatchesFilter(docInfo, filterQuery);
  if (!includeWholeDocument && !match.matches) return;
  const readyProfiles = includeWholeDocument || !filterQuery ? readyKnowledgeProfiles(docInfo) : match.profiles;
  if (readyProfiles.length) {
    readyProfiles.forEach((profile, index) => appendKnowledgeDocumentRow(
      parent, docInfo, sourceTopicId, allowChatSelection, selectionIndex, profile, index === 0, treeKey,
    ));
    return;
  }
  if (!filterQuery || includeWholeDocument || knowledgeDocumentNameMatchesFilter(docInfo, filterQuery)) {
    appendKnowledgeDocumentRow(parent, docInfo, sourceTopicId, allowChatSelection, selectionIndex, null, true, treeKey);
  }
}

/**
 * Creates and appends a topic node and its nested children.
 *
 * @param {HTMLElement} parent - Parent DOM element or hierarchy node.
 * @param {Object} topic - Knowledge topic record.
 * @param {boolean} allowChatSelection - Allow Chat Selection passed to this operation.
 * @param {string} treeKey - Tree Key passed to this operation.
 * @param {Object} tree - Knowledge tree data structure.
 * @param {Object} selectionIndex - Precomputed lookup maps for the current selection tree.
 * @param {string} [filterQuery] - Filter Query passed to this operation.
 * @param {boolean} [includeWholeSubtree] - Include Whole Subtree passed to this operation.
 * @returns {void} No value.
 */
function appendKnowledgeTopic(
  parent, topic, allowChatSelection, treeKey, tree, selectionIndex,
  filterQuery = '', includeWholeSubtree = false,
) {
  const topicMatched = includeWholeSubtree || Boolean(
    filterQuery && topic.name.toLocaleLowerCase().includes(filterQuery.toLocaleLowerCase())
  );
  if (filterQuery && !topicMatched && !knowledgeTopicMatchesFilter(topic, filterQuery)) return;

  const node = document.createElement('div');
  node.className = 'knowledge-tree-topic';
  node.dataset.knowledgeTopicId = topic.id;
  node.dataset.topicParentId = topic.parent_topic_id || '';
  node.dataset.dropTopic = topic.id;

  const hasChildren = Boolean((topic.documents || []).length || (topic.children || []).length);
  const collapsedSet = collapsedKnowledgeTopics[treeKey] || collapsedKnowledgeTopics.chat;
  // A filter temporarily reveals matching descendants without changing the
  // user's saved collapse state. Clearing the filter restores that state.
  const isCollapsed = !filterQuery && hasChildren && collapsedSet.has(topic.id);
  const row = document.createElement('div');
  row.className = 'knowledge-tree-topic-row';
  row.draggable = true;
  row.dataset.knowledgeDragKind = 'topic';
  row.dataset.knowledgeDragId = topic.id;
  row.dataset.dropTopic = topic.id;
  row.dataset.topicParentId = topic.parent_topic_id || '';

  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'knowledge-tree-toggle';
  toggle.textContent = isCollapsed ? '▸' : '▾';
  toggle.disabled = !hasChildren || Boolean(filterQuery);
  toggle.hidden = !hasChildren;
  toggle.title = isCollapsed ? 'Expand topic' : 'Collapse topic';
  toggle.setAttribute('aria-label', `${isCollapsed ? 'Expand' : 'Collapse'} ${topic.name}`);
  toggle.setAttribute('aria-expanded', String(!isCollapsed));
  toggle.dataset.knowledgeTopicToggle = topic.id;
  toggle.addEventListener('click', event => {
    event.preventDefault();
    event.stopPropagation();
    if (!hasChildren) return;
    if (collapsedSet.has(topic.id)) collapsedSet.delete(topic.id);
    else collapsedSet.add(topic.id);
    const nextCollapsed = collapsedSet.has(topic.id) && !String(knowledgeTreeFilters[treeKey] || '').trim();
    children.hidden = nextCollapsed;
    toggle.textContent = nextCollapsed ? '▸' : '▾';
    toggle.title = nextCollapsed ? 'Expand topic' : 'Collapse topic';
    toggle.setAttribute('aria-label', `${nextCollapsed ? 'Expand' : 'Collapse'} ${topic.name}`);
    toggle.setAttribute('aria-expanded', String(!nextCollapsed));
    node.classList.toggle('is-collapsed', nextCollapsed);
  });

  const summary = selectionIndex.topicSummary(topic);
  const check = document.createElement('input');
  check.type = 'checkbox';
  check.checked = summary.total
    ? summary.selected === summary.total
    : summary.inheritedSelected;
  check.indeterminate = summary.total > 0 && summary.selected > 0 && summary.selected < summary.total;
  check.disabled = !allowChatSelection;
  check.title = !allowChatSelection
    ? 'Open a chat to change its retrieval selection'
    : (treeKey === 'manager' && knowledgeChatState?.library_id !== knowledgeManagerLibraryId
      ? `Select this topic; the active chat will switch to ${knowledgeLibraries.find(item => item.id === knowledgeManagerLibraryId)?.name || 'this library'}`
      : `${summary.selected} of ${summary.total} descendant entries selected, including collapsed contents. Select to include all; clear to exclude all.`);
  check.setAttribute('aria-label', `Select all indexed profiles and pending files in topic ${topic.name}`);
  check.setAttribute('aria-checked', check.indeterminate ? 'mixed' : String(check.checked));
  if (allowChatSelection) {
    check.addEventListener('change', async () => {
      try {
        // Checkbox selection is independent of the blue management-row marker.
        // Manager selection switches the active chat to the managed library
        // only when the user actually changes a checkbox.
        if (treeKey === 'manager') await ensureKnowledgeManagerSelectionLibrary();
        setKnowledgeTopicSubtreeSelection(topic, tree, check.checked);
      } catch (error) {
        knowledgeJobStatus.textContent = error.message || String(error);
        renderKnowledgeTree();
      }
    });
  }

  const name = document.createElement('span');
  name.className = 'topic-name';
  name.textContent = topic.name;
  name.title = 'Virtual topic — moving/copying changes references only';
  const chunkCount = document.createElement('span');
  chunkCount.className = 'topic-chunk-count';
  chunkCount.textContent = `${Number(topic.chunk_count || 0).toLocaleString()} chunks`;

  const selectionCount = document.createElement('span');
  selectionCount.className = 'topic-selection-count';
  if (check.indeterminate) selectionCount.textContent = `${summary.selected}/${summary.total}`;
  selectionCount.title = check.indeterminate
    ? `${summary.selected} of ${summary.total} descendant entries are selected, including collapsed contents`
    : '';

  const actions = document.createElement('span');
  actions.className = 'knowledge-tree-actions';
  const makeChild = document.createElement('button');
  makeChild.type = 'button'; makeChild.textContent = '+'; makeChild.title = 'Create subtopic';
  makeChild.dataset.knowledgeAction = 'child'; makeChild.dataset.topicId = topic.id;
  const rename = document.createElement('button');
  rename.type = 'button'; rename.textContent = '✎'; rename.title = 'Rename topic';
  rename.dataset.knowledgeAction = 'rename'; rename.dataset.topicId = topic.id;
  const remove = document.createElement('button');
  remove.type = 'button'; remove.textContent = '×'; remove.title = 'Delete topic';
  remove.dataset.knowledgeAction = 'delete'; remove.dataset.topicId = topic.id;
  actions.append(makeChild, rename, remove);
  row.append(toggle, check, name, chunkCount, selectionCount, actions);
  node.appendChild(row);

  const children = document.createElement('div');
  children.className = 'knowledge-tree-children';
  children.dataset.dropTopic = topic.id;
  children.dataset.dropZone = 'inside';
  children.hidden = isCollapsed;
  node.classList.toggle('is-collapsed', isCollapsed);
  (topic.documents || []).forEach(item => appendKnowledgeDocument(
    children, item, topic.id, allowChatSelection, selectionIndex, filterQuery, topicMatched, treeKey,
  ));
  (topic.children || []).forEach(child => appendKnowledgeTopic(
    children, child, allowChatSelection, treeKey, tree, selectionIndex, filterQuery, topicMatched,
  ));
  if (children.children.length) node.appendChild(children);
  parent.appendChild(node);
}

/**
 * Renders a Knowledge library tree into the supplied DOM element.
 *
 * @param {Element} target - Target element or destination node.
 * @param {Object} tree - Knowledge tree data structure.
 * @param {boolean} [allowChatSelection] - Allow Chat Selection passed to this operation.
 * @param {string} [treeKey] - Tree Key passed to this operation.
 * @returns {void} No value.
 */
function renderKnowledgeTreeInto(target, tree, allowChatSelection = true, treeKey = 'chat') {
  if (!target || !tree) return;
  target.replaceChildren();
  const root = document.createElement('div');
  root.className = 'knowledge-tree-root';
  root.dataset.dropTopic = '';
  const selectionIndex = buildKnowledgeSelectionIndex(tree);
  const filterQuery = String(knowledgeTreeFilters[treeKey] || '').trim();

  const toolbar = document.createElement('div');
  toolbar.className = 'knowledge-tree-toolbar';
  const heading = document.createElement('div');
  heading.className = 'knowledge-tree-toolbar-heading';
  const rootLabel = document.createElement('strong');
  rootLabel.textContent = 'Library contents';
  const selectedSummary = document.createElement('span');
  selectedSummary.className = 'knowledge-tree-selection-summary';
  selectedSummary.textContent = `${selectionIndex.summary.selected} / ${selectionIndex.summary.total} items selected`;
  heading.append(rootLabel, selectedSummary);

  const filterRow = document.createElement('div');
  filterRow.className = 'knowledge-tree-filter-row';
  const filterInput = document.createElement('input');
  filterInput.type = 'search';
  filterInput.className = 'knowledge-tree-filter';
  filterInput.placeholder = 'Filter files, topics or embedding profiles…';
  filterInput.setAttribute('aria-label', 'Filter library files, topics and embedding profiles');
  filterInput.value = filterQuery;
  filterRow.appendChild(filterInput);

  const selectionControls = document.createElement('div');
  selectionControls.className = 'knowledge-tree-select-controls';
  const actions = [
    ['all', 'Select all'], ['none', 'Clear all'],
    ['filtered', 'Select filtered'], ['clear-filtered', 'Clear filtered'],
  ];
  for (const [mode, label] of actions) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.dataset.knowledgeSelectionAction = mode;
    button.disabled = !allowChatSelection || ((mode === 'filtered' || mode === 'clear-filtered') && !filterQuery);
    button.title = mode === 'all' ? 'Select every ready profile and selectable file in this library'
      : mode === 'none' ? 'Clear every profile selection in this library'
        : mode === 'filtered' ? 'Select only profiles matching the current filter'
          : 'Clear only profiles matching the current filter';
    selectionControls.appendChild(button);
  }


  const treeControls = document.createElement('div');
  treeControls.className = 'knowledge-tree-expand-controls';
  const expandAll = document.createElement('button');
  expandAll.type = 'button';
  expandAll.textContent = 'Expand all';
  expandAll.dataset.knowledgeExpandAll = 'true';
  expandAll.title = filterQuery ? 'Clear the filter to change topic expansion' : 'Expand all topics';
  expandAll.disabled = Boolean(filterQuery);
  const collapseAll = document.createElement('button');
  collapseAll.type = 'button';
  collapseAll.textContent = 'Collapse all';
  collapseAll.dataset.knowledgeCollapseAll = 'true';
  collapseAll.title = filterQuery ? 'Clear the filter to change topic expansion' : 'Collapse all topics';
  collapseAll.disabled = Boolean(filterQuery);
  treeControls.append(expandAll, collapseAll);
  toolbar.append(heading, filterRow, selectionControls, treeControls);
  root.appendChild(toolbar);

  (tree.topics || []).forEach(topic => appendKnowledgeTopic(
    root, topic, allowChatSelection, treeKey, tree, selectionIndex, filterQuery,
  ));
  const unassigned = (tree.unassigned_documents || []);
  const visibleUnassigned = unassigned.filter(docInfo => knowledgeDocumentMatchesFilter(docInfo, filterQuery).matches);
  if (visibleUnassigned.length) {
    const unassignedHeader = document.createElement('div');
    unassignedHeader.className = 'chat-tree-section-heading';
    unassignedHeader.textContent = 'Unassigned documents';
    root.appendChild(unassignedHeader);
    visibleUnassigned.forEach(item => appendKnowledgeDocument(
      root, item, null, allowChatSelection, selectionIndex, filterQuery, false, treeKey,
    ));
  }
  if (!root.querySelector('.knowledge-tree-topic, .knowledge-tree-document-row')) {
    const empty = document.createElement('div');
    empty.className = 'chat-tree-empty';
    empty.textContent = filterQuery
      ? 'No files or topics match this filter.'
      : 'No files or topics in this library yet. Add PDFs/TXT files in the importer above.';
    root.appendChild(empty);
  }
  target.appendChild(root);
}

/**
 * Renders the selected Knowledge tree view.
 *
 * @param {string} treeKey - Tree Key passed to this operation.
 * @returns {void} No value.
 */
function getKnowledgeManagerScopedTree(tree = knowledgeManagerTree, topicId = knowledgeManagerTopicId) {
  if (!tree || !topicId) return tree;
  const selectedTopic = flattenKnowledgeTopics(tree.topics || []).find(topic => topic.id === topicId);
  if (!selectedTopic) return tree;

  // A file can have independent references in multiple topics. Restrict the
  // management view to the selected topic branch so copies elsewhere do not
  // leak into this topic's visible/selectable file set.
  return {
    ...tree,
    topics: [selectedTopic],
    unassigned_documents: [],
    _knowledgeManagerScopeTopicId: String(topicId),
  };
}

/**
 * Renders the selected Knowledge tree view.
 *
 * @param {string} treeKey - Tree Key passed to this operation.
 * @returns {void} No value.
 */
function renderKnowledgeTreeView(treeKey) {
  if (treeKey === 'chat') {
    if (knowledgeTree) renderKnowledgeTreeInto(knowledgeTreeElement, knowledgeTree, true, 'chat');
    return;
  }
  if (!knowledgeManagerTree) return;
  const canEditChatSelection = Boolean(knowledgeChatState);
  const scopedTree = getKnowledgeManagerScopedTree(knowledgeManagerTree);
  renderKnowledgeTreeInto(knowledgeManagerTreeElement, scopedTree, canEditChatSelection, 'manager');
  if (knowledgeManagerTopicId) {
    const selectedNode = knowledgeManagerTreeElement?.querySelector(
      `[data-knowledge-topic-id="${CSS.escape(knowledgeManagerTopicId)}"]`
    );
    selectedNode?.classList.add('manager-topic-selected');
  }
}

/**
 * Renders the active chat Knowledge tree.
 *
 * @returns {void} No value.
 */
function renderKnowledgeTree() {
  renderKnowledgeTreeView('chat');
  renderKnowledgeTreeView('manager');
  renderIngestTopicOptions(ingestKnowledgeTree || knowledgeTree);
  renderKnowledgeManagerTopicOptions();
  if (typeof updateQueryExpansionHint === 'function') {
    updateQueryExpansionHint(window.latestKnowledgeStatus || null);
  }
}

/**
 * Collects the checked topic selection from the management tree.
 *
 * @param {Object} [tree] - Knowledge tree data structure.
 * @returns {*} Result of the operation.
 */
function getCheckedKnowledgeTopicSelection(tree = getKnowledgeManagerScopedTree()) {
  if (!tree || knowledgeChatState?.library_id !== knowledgeManagerLibraryId) {
    return {rootIds: [], topicIds: []};
  }
  const topics = flattenKnowledgeTopics(tree.topics || []);
  const topicById = new Map(topics.map(topic => [topic.id, topic]));
  const selectionIndex = buildKnowledgeSelectionIndex(tree);
  const checkedIds = new Set();

  for (const topic of topics) {
    const summary = selectionIndex.topicSummary(topic);
    const checked = summary.total > 0
      ? summary.selected === summary.total
      : summary.inheritedSelected;
    if (checked) checkedIds.add(topic.id);
  }

  // Keep only selected roots; deleting a selected parent already includes all
  // selected descendants. topicIds contains the complete set for the count.
  const rootIds = topics
    .filter(topic => {
      if (!checkedIds.has(topic.id)) return false;
      let parentId = topic.parent_topic_id;
      while (parentId) {
        if (checkedIds.has(parentId)) return false;
        parentId = topicById.get(parentId)?.parent_topic_id || null;
      }
      return true;
    })
    .map(topic => topic.id);
  const topicIds = new Set();
  for (const rootId of rootIds) {
    const rootTopic = topicById.get(rootId);
    if (rootTopic) flattenKnowledgeTopics([rootTopic]).forEach(topic => topicIds.add(topic.id));
  }
  return {rootIds, topicIds: [...topicIds]};
}

/**
 * Updates the target topic selected for ingestion.
 *
 * @param {string} topicId - Identifier of the Knowledge topic.
 * @returns {void} No value.
 */
function setKnowledgeManagerTopicTarget(topicId) {
  knowledgeManagerTopicId = String(topicId || '');
  if (knowledgeManagerTopicSelect) knowledgeManagerTopicSelect.value = knowledgeManagerTopicId;
  const hasTopic = Boolean(knowledgeManagerTopicId);
  const selectedTopicIds = getCheckedKnowledgeTopicSelection();
  const renameButton = document.getElementById('rename-knowledge-topic');
  const deleteButton = document.getElementById('delete-knowledge-topic');
  if (renameButton) renameButton.disabled = !hasTopic;
  if (deleteButton) {
    if (selectedTopicIds.topicIds.length) {
      deleteButton.textContent = `Delete selected topics (${selectedTopicIds.topicIds.length})`;
      deleteButton.disabled = false;
      deleteButton.title = 'Delete all fully checked topics and their descendants after one confirmation';
    } else {
      deleteButton.textContent = 'Delete topic';
      deleteButton.disabled = !hasTopic;
      deleteButton.title = 'Delete the blue-highlighted topic';
    }
  }
}

/**
 * Renders topic options in the Knowledge management selector.
 *
 * @returns {void} No value.
 */
function renderKnowledgeManagerTopicOptions() {
  if (!knowledgeManagerTopicSelect) return;
  const topics = flattenKnowledgeTopics(knowledgeManagerTree?.topics || []);
  const validIds = new Set(topics.map(topic => topic.id));
  if (knowledgeManagerTopicId && !validIds.has(knowledgeManagerTopicId)) knowledgeManagerTopicId = '';
  knowledgeManagerTopicSelect.replaceChildren();
  const rootOption = document.createElement('option');
  rootOption.value = '';
  rootOption.textContent = 'All topics in this library';
  knowledgeManagerTopicSelect.appendChild(rootOption);
  const topicMap = new Map(topics.map(topic => [topic.id, topic]));
  const selectionIndex = buildKnowledgeSelectionIndex(knowledgeManagerTree);
  topics.forEach(topic => {
    let depth = 0;
    let parentId = topic.parent_topic_id;
    while (parentId && topicMap.has(parentId)) {
      depth += 1;
      parentId = topicMap.get(parentId).parent_topic_id;
    }
    const summary = selectionIndex.topicSummary(topic);
    const checked = summary.total > 0
      ? summary.selected === summary.total
      : summary.inheritedSelected;
    const mixed = summary.total > 0 && summary.selected > 0 && summary.selected < summary.total;
    const marker = checked ? '✓ ' : mixed ? '◩ ' : '';
    const option = document.createElement('option');
    option.value = topic.id;
    option.textContent = `${marker}${'— '.repeat(depth)}${topic.name}`;
    knowledgeManagerTopicSelect.appendChild(option);
  });
  setKnowledgeManagerTopicTarget(knowledgeManagerTopicId);
}

/**
 * Renders topic options for the ingestion target selector.
 *
 * @param {Object} [tree] - Knowledge tree data structure.
 * @returns {*} Result of the operation.
 */
function renderIngestTopicOptions(tree = knowledgeTree) {
  if (!ingestTopicSelect || !tree) return;
  const selected = ingestTopicSelect.value;
  ingestTopicSelect.replaceChildren();
  const rootOption = document.createElement('option');
  rootOption.value = ''; rootOption.textContent = 'Library root (unassigned)';
  ingestTopicSelect.appendChild(rootOption);
  flattenKnowledgeTopics(tree.topics || []).forEach(topic => {
    const option = document.createElement('option');
    option.value = topic.id;
    const depth = (() => {
      let n = 0; let parent = topic.parent_topic_id;
      const byId = new Map(flattenKnowledgeTopics(tree.topics || []).map(item => [item.id, item]));
      while (parent && byId.has(parent)) { n += 1; parent = byId.get(parent).parent_topic_id; }
      return n;
    })();
    option.textContent = `${'— '.repeat(depth)}${topic.name}`;
    ingestTopicSelect.appendChild(option);
  });
  if ([...ingestTopicSelect.options].some(option => option.value === selected)) ingestTopicSelect.value = selected;
}

/**
 * Loads the Knowledge tree for the specified library.
 *
 * @param {string} libraryId - Identifier of the Knowledge library.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function loadKnowledgeTree(libraryId) {
  knowledgeTree = await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(libraryId)}/tree`);
  if (ingestLibrarySelect.value === libraryId || !ingestKnowledgeTree) {
    ingestKnowledgeTree = knowledgeTree;
  }
  pruneDeletedKnowledgeTopicSelections(knowledgeTree, libraryId);
  renderKnowledgeTree();
}

/**
 * Loads the independently selected management tree.
 *
 * @param {string} [libraryId] - Identifier of the Knowledge library.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function loadKnowledgeManagerTree(libraryId = knowledgeManagerLibraryId) {
  if (!libraryId) return false;
  const requestId = knowledgeManagerTreeRequestGate.begin();
  const tree = await knowledgeApi(`/api/knowledge/libraries/${encodeURIComponent(libraryId)}/tree`);

  // Tree requests can overlap during startup and model activation. Only the
  // newest request may replace the visible manager tree.
  if (!knowledgeManagerTreeRequestGate.isCurrent(requestId)) return false;

  knowledgeManagerLibraryId = libraryId;
  knowledgeManagerTree = tree;
  pruneDeletedKnowledgeTopicSelections(knowledgeManagerTree, libraryId);
  renderKnowledgeManagerTopicOptions();
  renderKnowledgeTree();
  return true;
}

/**
 * Keeps Library Management synchronized with the active chat library unless
 * the user has explicitly selected a different management library.
 *
 * @param {Object} [status] - Latest Knowledge status payload.
 * @param {Object} [options] - Synchronization options.
 * @param {boolean} [options.force=false] - Reload the tree even when its ID matches.
 * @returns {Promise<boolean>} Whether a tree load was requested and committed.
 */
async function syncKnowledgeManagerTreeToPreferredLibrary(
  status = window.latestKnowledgeStatus || {},
  {force = false} = {},
) {
  const targetLibraryId = resolveKnowledgeManagerLibraryTarget({
    libraries: knowledgeLibraries,
    chatLibraryId: knowledgeChatState?.library_id || '',
    activeLibraryId: status.active_library_id || '',
    managerLibraryId: knowledgeManagerLibraryId,
    managerLibraryUserSelected: knowledgeManagerLibraryUserSelected,
  });
  if (!targetLibraryId) return false;

  if (targetLibraryId !== knowledgeManagerLibraryId) {
    setKnowledgeManagerTopicTarget('');
  }
  knowledgeManagerLibraryId = targetLibraryId;
  if (knowledgeManagerLibrarySelect && knowledgeManagerLibrarySelect.value !== targetLibraryId) {
    knowledgeManagerLibrarySelect.value = targetLibraryId;
  }

  const currentTreeLibraryId = knowledgeManagerTree?.library?.id || '';
  if (!shouldRefreshKnowledgeManagerTree(targetLibraryId, currentTreeLibraryId, force)) {
    return false;
  }
  return loadKnowledgeManagerTree(targetLibraryId);
}

/**
 * Removes chat topic selections whose topics no longer exist in a refreshed tree.
 *
 * @param {Object} tree - Fresh Knowledge tree returned by the backend.
 * @param {string} libraryId - Library owning the tree.
 * @returns {boolean} Whether stale selections were removed.
 */
function pruneDeletedKnowledgeTopicSelections(tree, libraryId) {
  if (!knowledgeChatState || knowledgeChatState.library_id !== libraryId || !tree) return false;
  const validTopicIds = new Set(flattenKnowledgeTopics(tree.topics || []).map(topic => String(topic.id)));
  const previous = knowledgeChatState.selection || [];
  const next = previous.filter(item =>
    item.item_type !== 'topic' || validTopicIds.has(String(item.item_id))
  );
  if (next.length === previous.length) return false;
  knowledgeChatState.selection = next;
  saveKnowledgeChatSettings().catch(error => {
    if (knowledgeJobDetails) {
      knowledgeJobDetails.textContent = `Library tree refreshed, but stale topic selections could not be saved: ${error.message || error}`;
    }
  });
  return true;
}

/**
 * Synchronizes both visible tree views after a topic or subtree was deleted.
 *
 * @param {string} libraryId - Library from which the topic was deleted.
 * @param {Iterable<string>} deletedTopicIds - Deleted topic and descendant IDs.
 * @param {string} [sourceView='manager'] - Tree that initiated the deletion.
 * @returns {Promise<void>} Resolves after trees and status have been refreshed.
 */
async function refreshKnowledgeAfterTopicDeletion(libraryId, deletedTopicIds, sourceView = 'manager') {
  const deletedTopicIdSet = new Set(Array.from(deletedTopicIds || [], id => String(id)));
  if (knowledgeChatState?.library_id === libraryId && deletedTopicIdSet.size) {
    knowledgeChatState.selection = (knowledgeChatState.selection || []).filter(item =>
      item.item_type !== 'topic' || !deletedTopicIdSet.has(String(item.item_id))
    );
    try {
      await saveKnowledgeChatSettings();
    } catch (saveError) {
      knowledgeJobDetails.textContent = `Topic deleted, but chat selection could not be saved: ${saveError.message || saveError}`;
    }
  }

  if (knowledgeManagerLibraryId === libraryId || sourceView === 'manager') {
    if (deletedTopicIdSet.has(String(knowledgeManagerTopicId))) setKnowledgeManagerTopicTarget('');
    await loadKnowledgeManagerTree(libraryId);
  }
  if (knowledgeChatState?.library_id === libraryId) {
    await loadKnowledgeTree(libraryId);
  }
  await refreshKnowledgeStatus().catch(error => {
    knowledgeJobDetails.textContent = `Tree updated; status refresh failed: ${error.message || error}`;
  });
}

/**
 * Sets an editable Top-K field. Its datalist provides optional preset values.
 *
 * @param {string} inputId - Number input element ID.
 * @param {number} value - Validated Top-K value.
 * @returns {void} No value.
 */
function setKnowledgeTopKControl(inputId, value) {
  const input = document.getElementById(inputId);
  if (input) input.value = String(value);
}

/**
 * Reads a stored Top-K setting and protects the UI from invalid legacy values.
 *
 * @param {*} value - Stored setting value.
 * @param {number} fallback - Default used when the stored value is invalid.
 * @returns {number} Integer from 1 through 1000.
 */
function normalizeKnowledgeTopK(value, fallback) {
  const parsed = Number(value);
  return Number.isInteger(parsed) && parsed >= 1 && parsed <= 1000
    ? parsed : fallback;
}

/**
 * Synchronizes plagiarism controls with the server-resolved enabled document count.
 *
 * @returns {void} No value.
 */
function syncKnowledgePlagiarismControls() {
  const enabledInput = document.getElementById('chat-use-plagiarism');
  const distanceInput = document.getElementById('chat-plagiarism-max-distance');
  const scoreInput = document.getElementById('chat-plagiarism-min-score');
  const help = document.getElementById('knowledge-plagiarism-help');
  if (!enabledInput || !distanceInput || !scoreInput) return;

  const selectedCount = Number(knowledgeChatState?.enabled_document_count || 0);
  const knowledgeEnabled = Boolean(knowledgeChatState?.enabled);
  const eligible = knowledgeEnabled && selectedCount >= 2;
  enabledInput.checked = Boolean(knowledgeChatState?.plagiarism_enabled);
  enabledInput.disabled = !eligible;
  distanceInput.value = String(knowledgeChatState?.plagiarism_max_distance ?? 0.20);
  scoreInput.value = String(knowledgeChatState?.plagiarism_min_reranker_score ?? 0.0);
  distanceInput.disabled = !eligible || !enabledInput.checked;
  scoreInput.disabled = !eligible || !enabledInput.checked || !knowledgeChatState?.use_reranker;
  if (help) {
    if (!knowledgeEnabled) help.textContent = 'Enable Knowledge to run the document comparison.';
    else if (selectedCount < 2) help.textContent = `Select at least two enabled documents. Currently enabled: ${selectedCount}.`;
    else help.textContent = `${selectedCount} enabled documents. The comparison runs when you send a chat message; existing vectors are reused.`;
  }
}

/**
 * Loads the active chat Knowledge selections and profiles.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function loadKnowledgeChatState() {
  knowledgeChatState = await knowledgeApi(`/api/knowledge/chat/${encodeURIComponent(sessionId)}`);
  const libraryId = knowledgeChatState.library_id || knowledgeLibraries[0]?.id || 'default';
  knowledgeChatState.library_id = libraryId;
  knowledgeChatState.profiles = Array.isArray(knowledgeChatState.profiles) ? knowledgeChatState.profiles : [];
  knowledgeLibrarySelect.value = libraryId;
  const activeParserLibraryId = window.latestKnowledgeStatus?.active_library_id;
  const parserLibraryId = knowledgeLibraries.some(item => item.id === activeParserLibraryId)
    ? activeParserLibraryId : libraryId;
  ingestLibrarySelect.value = parserLibraryId;
  document.getElementById('chat-use-knowledge').checked = Boolean(knowledgeChatState.enabled);
  document.getElementById('chat-use-reranker').checked = Boolean(knowledgeChatState.use_reranker);
  knowledgeChatState.enabled_document_count = Number(knowledgeChatState.enabled_document_count || 0);
  knowledgeChatState.plagiarism_enabled = Boolean(knowledgeChatState.plagiarism_enabled);
  knowledgeChatState.plagiarism_max_distance = Number(knowledgeChatState.plagiarism_max_distance ?? 0.20);
  knowledgeChatState.plagiarism_min_reranker_score = Number(knowledgeChatState.plagiarism_min_reranker_score ?? 0.0);
  const finalSnippetCount = normalizeKnowledgeTopK(knowledgeChatState.result_count, 10);
  const savedCandidateCount = Math.max(
    finalSnippetCount, normalizeKnowledgeTopK(knowledgeChatState.candidate_count, 30)
  );
  setKnowledgeTopKControl('chat-result-count', finalSnippetCount);
  setKnowledgeTopKControl('chat-candidate-count', savedCandidateCount);
  knowledgeChatState.result_count = finalSnippetCount;
  knowledgeChatState.candidate_count = savedCandidateCount;
  await loadKnowledgeTree(libraryId);
  syncKnowledgePlagiarismControls();
  if (parserLibraryId !== libraryId) {
    ingestKnowledgeTree = await knowledgeApi(
      `/api/knowledge/libraries/${encodeURIComponent(parserLibraryId)}/tree`
    );
    renderIngestTopicOptions(ingestKnowledgeTree);
  } else {
    ingestKnowledgeTree = knowledgeTree;
    renderIngestTopicOptions(ingestKnowledgeTree);
  }
  await loadSystemPrompt();
  // Chat state is the most authoritative initial source for the preferred
  // library. Refresh Library Management after it has been resolved, not only
  // when the Knowledge dialog happens to be open.
  await syncKnowledgeManagerTreeToPreferredLibrary(window.latestKnowledgeStatus || {});
}

/**
 * Refreshes Knowledge model, storage, and ingestion status.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function refreshKnowledgeStatus() {
  const status = await knowledgeApi('/api/knowledge/status');
  window.latestKnowledgeStatus = status;
  if (!isKnowledgeModelPathManual('embedder') && !knowledgeEmbedderSelect?.value) {
    setKnowledgeModelPath('embedder', status.embedder_path || DEFAULT_KNOWLEDGE_EMBEDDER, 'backend');
  }
  if (!isKnowledgeModelPathManual('reranker')) {
    setKnowledgeModelPath('reranker', status.reranker_path || DEFAULT_KNOWLEDGE_RERANKER, 'backend');
  }
  // Apply backend values locally instead of depending on the later-loaded
  // ingestion script's input helper. This keeps Knowledge status refresh
  // independent of cross-file declaration timing and stale frontend caches.
  const chunkSizeInput = document.getElementById('knowledge-chunk-size');
  const chunkOverlapInput = document.getElementById('knowledge-chunk-overlap');
  const rawChunkSize = Number.parseInt(status.chunk_size, 10);
  const chunkSize = Number.isFinite(rawChunkSize)
    ? Math.max(1, Math.min(5000, rawChunkSize)) : 2000;
  const rawChunkOverlap = Number.parseInt(status.chunk_overlap, 10);
  const maxChunkOverlap = Math.max(0, Math.min(4999, chunkSize - 1));
  const chunkOverlap = Number.isFinite(rawChunkOverlap)
    ? Math.max(0, Math.min(maxChunkOverlap, rawChunkOverlap)) : 200;
  if (chunkSizeInput) chunkSizeInput.value = String(chunkSize);
  if (chunkOverlapInput) chunkOverlapInput.value = String(chunkOverlap);
  knowledgeEmbedderLoaded = Boolean(status.embedder_loaded);
  const startupModels = status.startup_model_status || {};
  const embedderStartup = startupModels.embedder || {};
  const rerankerStartup = startupModels.reranker || {};
  knowledgeEmbedderStatus.textContent = status.embedder_loaded
    ? `Loaded: ${status.embedder_name} · ${status.embedder_device || (Number(status.embedder_gpu_layers) === 0 ? 'CPU' : 'GPU')}`
    : (['pending', 'loading'].includes(embedderStartup.status)
      ? (embedderStartup.message || 'Loading at startup…')
      : (embedderStartup.message || 'Not loaded'));
  knowledgeRerankerStatus.textContent = status.reranker_loaded
    ? `Loaded: ${status.reranker_name} · ${status.reranker_device || (Number(status.reranker_gpu_layers) === 0 ? 'CPU' : 'GPU')}`
    : (['pending', 'loading'].includes(rerankerStartup.status)
      ? (rerankerStartup.message || 'Loading at startup…')
      : (rerankerStartup.message || 'Not loaded'));
  knowledgeIndexStats.textContent = `${status.indexed_document_count} / ${status.document_count} indexed documents · ${status.chunk_count} chunks`;
  knowledgeStoragePath.textContent = `Metadata and vectors: ${status.storage_path}`;
  knowledgeLibraries = status.libraries || [];
  knowledgeEmbedders = status.embedders || [];
  if (typeof refreshKnowledgeEmbedderControls === 'function') {
    refreshKnowledgeEmbedderControls(status);
  }
  const activeParserLibraryId = knowledgeLibraries.some(item => item.id === status.active_library_id)
    ? status.active_library_id : '';
  const selectValues = [
    [knowledgeLibrarySelect, knowledgeLibrarySelect.value],
    [ingestLibrarySelect, activeParserLibraryId || ingestLibrarySelect.value],
    [knowledgeManagerLibrarySelect, knowledgeManagerLibrarySelect.value || knowledgeManagerLibraryId],
  ];
  for (const [select] of selectValues) {
    if (!select) continue;
    select.replaceChildren();
    knowledgeLibraries.forEach(library => {
      const option = document.createElement('option');
      option.value = library.id;
      const label = library.display_name || (library.embedder_name ? `${library.name} · ${library.embedder_name}` : library.name);
      option.textContent = `${label} (${library.document_count})`;
      select.appendChild(option);
    });
  }
  if (knowledgeLibraries.length) {
    const fallback = knowledgeLibraries[0].id;
    for (const [select, previousValue] of selectValues) {
      if (!select) continue;
      select.value = knowledgeLibraries.some(item => item.id === previousValue) ? previousValue : fallback;
    }
    knowledgeManagerLibraryId = knowledgeManagerLibrarySelect?.value || fallback;
  }

  // Keep the manager tree synchronized even while the dialog is closed. This
  // is important on first startup: Chat may finish resolving its library before
  // the user opens Knowledge. An explicit manager-library choice still wins.
  try {
    await syncKnowledgeManagerTreeToPreferredLibrary(status);
  } catch (error) {
    if (knowledgeJobStatus) {
      knowledgeJobStatus.textContent = `Library contents refresh failed: ${error.message || error}`;
    }
  }

  updateKnowledgeModeButtons();
  if (typeof updateQueryExpansionHint === 'function') updateQueryExpansionHint(status);
  const startupPending = [embedderStartup.status, rerankerStartup.status]
    .some(value => value === 'pending' || value === 'loading');
  if (startupPending && knowledgeStartupPollTimer === null) {
    knowledgeStartupPollTimer = window.setInterval(() => {
      refreshKnowledgeStatus().catch(error => {
        knowledgeEmbedderStatus.textContent = `Startup status unavailable: ${error.message}`;
      });
    }, 1500);
  } else if (!startupPending && knowledgeStartupPollTimer !== null) {
    window.clearInterval(knowledgeStartupPollTimer);
    knowledgeStartupPollTimer = null;
  }
}

/**
 * Loads the Knowledge manager data and refreshes its controls.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function loadKnowledgeManager() {
  await refreshKnowledgeStatus();
  await loadKnowledgeChatState();
  // Force one fresh read on each explicit open so files added while the
  // dialog was closed are visible immediately.
  await syncKnowledgeManagerTreeToPreferredLibrary(window.latestKnowledgeStatus || {}, {force: true});
}

