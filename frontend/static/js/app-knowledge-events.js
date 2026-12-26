/**
 * @fileoverview Knowledge tree and file queue event wiring, including drag/drop interactions.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

const knowledgeTreeTargets = [knowledgeTreeElement, knowledgeManagerTreeElement].filter(Boolean);
for (const knowledgeTreeTarget of knowledgeTreeTargets) {
  const isManagerTree = knowledgeTreeTarget === knowledgeManagerTreeElement;
  const treeKey = isManagerTree ? 'manager' : 'chat';
  knowledgeTreeTarget.addEventListener('input', event => {
    const filterInput = event.target.closest('.knowledge-tree-filter');
    if (!filterInput) return;
    knowledgeTreeFilters[treeKey] = filterInput.value.trim();
    const cursor = filterInput.selectionStart ?? filterInput.value.length;
    renderKnowledgeTreeView(treeKey);
    const replacement = knowledgeTreeTarget.querySelector('.knowledge-tree-filter');
    replacement?.focus();
    replacement?.setSelectionRange(cursor, cursor);
  });
  knowledgeTreeTarget.addEventListener('click', async event => {
    const collapsedSet = collapsedKnowledgeTopics[treeKey];
    const treeData = isManagerTree ? getKnowledgeManagerScopedTree(knowledgeManagerTree) : knowledgeTree;
    const canEditSelection = Boolean(knowledgeChatState);
    const selectionAction = event.target.closest('[data-knowledge-selection-action]');
    if (selectionAction && canEditSelection && treeData) {
      try {
        if (isManagerTree) await ensureKnowledgeManagerSelectionLibrary();
        applyKnowledgeTreeBulkSelection(treeData, selectionAction.dataset.knowledgeSelectionAction,
          knowledgeTreeFilters[treeKey]);
      } catch (error) {
        knowledgeJobStatus.textContent = error.message || String(error);
      }
      return;
    }
    const collapseAllButton = event.target.closest('[data-knowledge-collapse-all]');
    const expandAllButton = event.target.closest('[data-knowledge-expand-all]');
    if (collapseAllButton || expandAllButton) {
      const allTopics = flattenKnowledgeTopics(treeData?.topics || []);
      if (collapseAllButton) {
        allTopics.forEach(topic => {
          if ((topic.documents || []).length || (topic.children || []).length) collapsedSet.add(topic.id);
        });
      } else {
        collapsedSet.clear();
      }
      renderKnowledgeTree();
      return;
    }
    if (isManagerTree) {
      const topicRow = event.target.closest('.knowledge-tree-topic-row');
      const clickedControl = event.target.closest(
        'input, button, select, [data-knowledge-action], .knowledge-tree-actions'
      );
      if (topicRow && !clickedControl) {
        const node = topicRow.closest('[data-knowledge-topic-id]');
        if (node) {
          setKnowledgeManagerTopicTarget(node.dataset.knowledgeTopicId);
          renderKnowledgeTree();
        }
      }
    }

    const button = event.target.closest('[data-knowledge-action]');
    if (!button) return;
    // Defensive guard: even a stale or manually injected sidebar control must
    // not be able to trigger document removal outside Library Management.
    if (button.dataset.knowledgeAction === 'delete-document' && !isManagerTree) return;
    const topicId = button.dataset.topicId;
    const action = button.dataset.knowledgeAction;
    const libraryId = isManagerTree ? knowledgeManagerLibraryId : knowledgeChatState?.library_id;
    const tree = isManagerTree ? knowledgeManagerTree : knowledgeTree;
    const view = isManagerTree ? 'manager' : 'chat';
    if (!libraryId || !tree) return;
    try {
      if (action === 'child') {
        await createKnowledgeTopic(topicId, libraryId, view);
      } else if (action === 'rename') {
        const topic = flattenKnowledgeTopics(tree.topics || []).find(item => item.id === topicId);
        const name = await promptName('Rename topic', 'Topic name', topic?.name || '');
        if (name !== null) {
          await knowledgeApi(`/api/knowledge/topics/${encodeURIComponent(topicId)}`, {
            method: 'PATCH', body: JSON.stringify({name})
          });
          await refreshKnowledgeStatus();
          await reloadKnowledgeTreeView(libraryId, view);
        }
      } else if (action === 'delete') {
        // A visible row can outlive a topic removed from another view/session.
        // Refresh before deriving the subtree or submitting its ID.
        await reloadKnowledgeTreeView(libraryId, view);
        const freshTree = isManagerTree ? knowledgeManagerTree : knowledgeTree;
        const topic = flattenKnowledgeTopics(freshTree?.topics || []).find(item => item.id === topicId);
        if (!topic) {
          knowledgeJobStatus.textContent = 'The topic was already deleted. The visible tree has been refreshed.';
          return;
        }
        if (window.confirm(`Delete topic "${topic?.name || ''}"? Documents remain indexed and become unassigned unless referenced elsewhere.`)) {
          let deleteResult;
          try {
            deleteResult = await knowledgeApi(
              `/api/knowledge/topics/${encodeURIComponent(topicId)}`, {method: 'DELETE'}
            );
          } catch (error) {
            await reloadKnowledgeTreeView(libraryId, view).catch(() => {});
            await refreshKnowledgeStatus().catch(() => {});
            if (/no longer exist|not found/i.test(error.message || String(error))) {
              knowledgeJobStatus.textContent = 'The topic was already deleted elsewhere. The visible tree has been refreshed.';
              return;
            }
            throw error;
          }
          const fallbackDeletedTopicIds = flattenKnowledgeTopics([topic]).map(item => item.id);
          const deletedTopicIdSet = new Set(deleteResult.deleted_topic_ids || fallbackDeletedTopicIds);
          await refreshKnowledgeAfterTopicDeletion(libraryId, deletedTopicIdSet, view);
          const cleanupErrors = Array.isArray(deleteResult.vector_cleanup_errors)
            ? deleteResult.vector_cleanup_errors : [];
          const cleanupWarning = deleteResult.vector_cleanup_error
            || (cleanupErrors.length ? cleanupErrors.join('; ') : '');
          knowledgeJobStatus.textContent = cleanupWarning
            ? `WARNING: Topic deleted, but vector cleanup failed; stale vector rows may remain: ${cleanupWarning}`
            : `Deleted topic "${topic.name}".`;
        }
      } else if (action === 'delete-document') {
        const documentId = button.dataset.documentId;
        const sourceTopicId = button.dataset.sourceTopicId || null;
        const removeRootReference = button.dataset.removeRootReference === 'true';
        const allDocuments = [
          ...(tree.unassigned_documents || []),
          ...flattenKnowledgeTopics(tree.topics || []).flatMap(topic => topic.documents || [])
        ];
        const doc = allDocuments.find(item => item.id === documentId);
        const label = doc?.file_name || 'this file';
        const placement = sourceTopicId ? 'this topic placement'
          : removeRootReference ? 'this root placement' : 'this library';
        if (!window.confirm(
          `Remove "${label}" from ${placement}?\n\n` +
          'The original PDF/TXT file on disk will NOT be deleted. Other topic/library references keep their embeddings.'
        )) return;

        const query = sourceTopicId
          ? `?source_topic_id=${encodeURIComponent(sourceTopicId)}`
          : removeRootReference ? '?remove_root_reference=true' : '';
        let result;
        try {
          result = await knowledgeApi(
            `/api/knowledge/libraries/${encodeURIComponent(libraryId)}/documents/${encodeURIComponent(documentId)}${query}`,
            {method: 'DELETE'}
          );
        } catch (error) {
          // Also refresh stale rows when a delete races with another window.
          await reloadKnowledgeTreeView(libraryId, view).catch(() => {});
          await refreshKnowledgeStatus().catch(() => {});
          throw error;
        }
        if (result.removed_from_library && knowledgeChatState?.library_id === libraryId) {
          knowledgeChatState.selection = (knowledgeChatState.selection || []).filter(item =>
            !(item.item_type === 'document' && item.item_id === documentId)
          );
          try {
            await saveKnowledgeChatSettings();
          } catch (saveError) {
            knowledgeJobDetails.textContent = `File removed, but chat selection could not be saved: ${saveError.message || saveError}`;
          }
        }
        // Reload the placement tree before status counters so a failed status
        // request cannot leave the removed topic/file visible in the GUI.
        await reloadKnowledgeTreeView(libraryId, view);
        await refreshKnowledgeStatus().catch(error => {
          knowledgeJobDetails.textContent = `Tree updated; status refresh failed: ${error.message || error}`;
        });
        knowledgeJobStatus.textContent = result.document_deleted
          ? 'File removed from the library. Its vector entries were deleted; the original file remains on disk.'
          : result.removed_from_library
            ? 'File removed from this library. Other libraries and their shared embeddings were preserved.'
            : result.removed_from_root
              ? 'Root placement removed. Topic references and embeddings were preserved.'
              : 'File removed from this topic only. Other topic references and embeddings were preserved.';
        const vectorCleanupErrors = Array.isArray(result.vector_cleanup_errors)
          ? result.vector_cleanup_errors : [];
        const vectorCleanupMessage = result.vector_cleanup_error
          || (vectorCleanupErrors.length ? vectorCleanupErrors.join('; ') : '');
        if (vectorCleanupMessage) {
          knowledgeJobDetails.textContent = `WARNING: Vector cleanup failed. The document was removed from the library, but stale vector rows may remain. ${vectorCleanupMessage}`;
        }
      }
    } catch (error) {
      knowledgeJobStatus.textContent = error.message || String(error);
    }
  });

  let activeKnowledgeDragPayload = null;

  function clearKnowledgeDropMarkers() {
    knowledgeTreeTarget.querySelectorAll('.drop-before, .drop-after, .drop-inside, .drag-over')
      .forEach(element => element.classList.remove('drop-before', 'drop-after', 'drop-inside', 'drag-over'));
  }

  function nextTopicSiblingId(topicNode) {
    const parent = topicNode?.parentElement;
    if (!parent) return null;
    const siblings = Array.from(parent.children).filter(element => element.classList.contains('knowledge-tree-topic'));
    const index = siblings.indexOf(topicNode);
    for (const sibling of siblings.slice(index + 1)) {
      const id = sibling.dataset.knowledgeTopicId;
      if (id) return id;
    }
    return null;
  }

  function nextDocumentSiblingId(documentRow, topicId) {
    const parent = documentRow?.parentElement;
    if (!parent) return null;
    const siblings = Array.from(parent.children).filter(element =>
      element.classList.contains('knowledge-tree-document-row') &&
      (element.dataset.knowledgeSourceTopic || null) === (topicId || null)
    );
    const index = siblings.indexOf(documentRow);
    for (const sibling of siblings.slice(index + 1)) {
      const id = sibling.dataset.knowledgeDropDocumentId;
      if (id) return id;
    }
    return null;
  }

  function resolveKnowledgeDrop(event, payload) {
    if (!payload) return null;

    const documentTarget = event.target.closest('.knowledge-tree-document-row[data-knowledge-drop-document-id]');
    if (documentTarget) {
      const targetDocumentId = documentTarget.dataset.knowledgeDropDocumentId;
      const targetTopicId = documentTarget.dataset.knowledgeSourceTopic || null;
      if (payload.kind === 'document') {
        const rect = documentTarget.getBoundingClientRect();
        const ratio = rect.height > 0 ? (event.clientY - rect.top) / rect.height : 0.5;
        const insertBeforeDocumentId = ratio < 0.5
          ? targetDocumentId
          : nextDocumentSiblingId(documentTarget, targetTopicId);
        return {
          element: documentTarget,
          marker: ratio < 0.5 ? 'drop-before' : 'drop-after',
          placement: {targetTopicId, insertBeforeDocumentId}
        };
      }
      // A topic dropped on a file is placed inside that file's current topic.
      return {element: documentTarget, marker: 'drop-inside', placement: {
        targetParentId: targetTopicId, insertBeforeTopicId: null
      }};
    }

    const topicRow = event.target.closest('.knowledge-tree-topic-row[data-drop-topic]');
    if (topicRow) {
      const topicId = topicRow.dataset.dropTopic || null;
      const topicNode = topicRow.closest('.knowledge-tree-topic');
      if (payload.kind === 'topic') {
        const rect = topicRow.getBoundingClientRect();
        const ratio = rect.height > 0 ? (event.clientY - rect.top) / rect.height : 0.5;
        if (ratio < 0.25) {
          return {element: topicRow, marker: 'drop-before', placement: {
            targetParentId: topicNode?.dataset.topicParentId || null,
            insertBeforeTopicId: topicId
          }};
        }
        if (ratio > 0.75) {
          return {element: topicRow, marker: 'drop-after', placement: {
            targetParentId: topicNode?.dataset.topicParentId || null,
            insertBeforeTopicId: nextTopicSiblingId(topicNode)
          }};
        }
        return {element: topicRow, marker: 'drop-inside', placement: {
          targetParentId: topicId, insertBeforeTopicId: null
        }};
      }
      // Files dropped onto a topic header are added inside that topic.
      return {element: topicRow, marker: 'drop-inside', placement: {targetTopicId: topicId}};
    }

    const childrenTarget = event.target.closest('.knowledge-tree-children[data-drop-topic]');
    if (childrenTarget) {
      const targetTopicId = childrenTarget.dataset.dropTopic || null;
      return {
        element: childrenTarget,
        marker: 'drop-inside',
        placement: payload.kind === 'topic'
          ? {targetParentId: targetTopicId, insertBeforeTopicId: null}
          : {targetTopicId}
      };
    }

    const topicContainerTarget = event.target.closest('.knowledge-tree-topic[data-drop-topic]');
    if (topicContainerTarget) {
      const targetTopicId = topicContainerTarget.dataset.dropTopic || null;
      return {
        element: topicContainerTarget,
        marker: 'drop-inside',
        placement: payload.kind === 'topic'
          ? {targetParentId: targetTopicId, insertBeforeTopicId: null}
          : {targetTopicId}
      };
    }

    const rootTarget = event.target.closest('.knowledge-tree-root[data-drop-topic]');
    if (rootTarget) {
      return {
        element: rootTarget,
        marker: 'drop-inside',
        placement: payload.kind === 'topic'
          ? {targetParentId: null, insertBeforeTopicId: null}
          : {targetTopicId: null, insertBeforeDocumentId: null}
      };
    }
    return null;
  }

  knowledgeTreeTarget.addEventListener('dragstart', event => {
    const source = event.target.closest('[data-knowledge-drag-kind][data-knowledge-drag-id]');
    if (!source) return;
    if (event.target.closest('.knowledge-tree-actions, .knowledge-tree-document-actions, input')) {
      event.preventDefault();
      return;
    }
    activeKnowledgeDragPayload = {
      kind: source.dataset.knowledgeDragKind,
      id: source.dataset.knowledgeDragId,
      sourceTopicId: source.dataset.knowledgeSourceTopic || null
    };
    event.dataTransfer.effectAllowed = 'copyMove';
    event.dataTransfer.setData('application/json', JSON.stringify(activeKnowledgeDragPayload));
  });

  knowledgeTreeTarget.addEventListener('dragover', event => {
    const descriptor = resolveKnowledgeDrop(event, activeKnowledgeDragPayload);
    if (!descriptor) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = event.ctrlKey || event.metaKey ? 'copy' : 'move';
    clearKnowledgeDropMarkers();
    descriptor.element.classList.add(descriptor.marker);
  });

  knowledgeTreeTarget.addEventListener('dragleave', event => {
    const target = event.target.closest('.knowledge-tree-topic-row, .knowledge-tree-document-row, .knowledge-tree-children, .knowledge-tree-root');
    if (target && !target.contains(event.relatedTarget)) {
      target.classList.remove('drop-before', 'drop-after', 'drop-inside', 'drag-over');
    }
  });

  knowledgeTreeTarget.addEventListener('drop', event => {
    let payload = activeKnowledgeDragPayload;
    try {
      payload = JSON.parse(event.dataTransfer.getData('application/json')) || payload;
    } catch (_) {
      // Use the in-memory drag payload for browsers that restrict getData during drop.
    }
    const descriptor = resolveKnowledgeDrop(event, payload);
    clearKnowledgeDropMarkers();
    activeKnowledgeDragPayload = null;
    if (!descriptor) return;
    event.preventDefault();
    if (!payload?.id || !['topic', 'document'].includes(payload.kind)) return;
    if (payload.kind === 'topic' && descriptor.placement.targetParentId === payload.id) return;
    if (payload.kind === 'topic' && descriptor.placement.insertBeforeTopicId === payload.id) {
      // A topic cannot be positioned immediately before itself.
      return;
    }
    const copyItem = Boolean(event.ctrlKey || event.metaKey);
    const libraryId = isManagerTree ? knowledgeManagerLibraryId : knowledgeChatState?.library_id;
    const view = isManagerTree ? 'manager' : 'chat';
    transferKnowledgeItem(
      payload.kind, payload.id, payload.sourceTopicId, copyItem, libraryId, view, descriptor.placement
    ).catch(error => { knowledgeJobStatus.textContent = error.message || String(error); });
  });

  knowledgeTreeTarget.addEventListener('dragend', () => {
    activeKnowledgeDragPayload = null;
    clearKnowledgeDropMarkers();
  });
}

