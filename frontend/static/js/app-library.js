/**
 * @fileoverview Chat and folder library rendering, navigation, persistence, and drag/drop operations.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

/**
 * Flattens nested folder data into a single list.
 *
 * @param {Array<*>} [folders] - Folders passed to this operation.
 * @returns {Array<Object>} Result of the operation.
 */
function flattenFolders(folders = []) {
  return (folders || []).flatMap(folder => [folder, ...flattenFolders(folder.children || [])]);
}

/**
 * Flattens chat entries from the library tree into a single list.
 *
 * @param {Object} [library] - Library passed to this operation.
 * @returns {Array<Object>} Result of the operation.
 */
function flattenChats(library = chatLibrary) {
  return [
    ...(library.root_chats || []),
    ...flattenFolders(library.folders || []).flatMap(folder => folder.chats || [])
  ];
}

/**
 * Finds a chat by its identifier in the loaded library tree.
 *
 * @param {string} chatId - Identifier of the target chat.
 * @returns {Object|null} Result of the operation.
 */
function findChat(chatId) {
  return flattenChats().find(chat => chat.id === chatId) || null;
}

/**
 * Finds a folder by its identifier in the loaded library tree.
 *
 * @param {string} folderId - Identifier of the target folder, or null for the root.
 * @returns {Object|null} Result of the operation.
 */
function findFolder(folderId) {
  return flattenFolders(chatLibrary.folders || []).find(folder => folder.id === folderId) || null;
}

/**
 * Creates and appends one chat item to the chat library tree.
 *
 * @param {HTMLElement} parent - Parent DOM element or hierarchy node.
 * @param {Object} chat - Chat passed to this operation.
 * @returns {void} No value.
 */
function appendChatTreeItem(parent, chat) {
  const row = document.createElement('div');
  row.className = 'chat-tree-chat-row';
  row.dataset.chatId = chat.id;
  row.dataset.dragKind = 'chat';
  row.dataset.dragId = chat.id;
  row.draggable = true;

  const select = document.createElement('button');
  select.type = 'button';
  select.className = 'chat-tree-chat';
  select.dataset.treeAction = 'select-chat';
  select.dataset.chatId = chat.id;
  select.textContent = chat.title || 'New chat';
  select.title = chat.title || 'New chat';
  select.setAttribute('role', 'treeitem');
  if (chat.id === sessionId) {
    select.classList.add('is-active');
    select.setAttribute('aria-current', 'page');
  }

  const rename = document.createElement('button');
  rename.type = 'button';
  rename.className = 'chat-tree-action';
  rename.dataset.treeAction = 'rename-chat';
  rename.dataset.chatId = chat.id;
  rename.title = 'Rename chat';
  rename.setAttribute('aria-label', `Rename ${chat.title || 'chat'}`);
  rename.textContent = '✎';
  rename.draggable = false;

  const remove = document.createElement('button');
  remove.type = 'button';
  remove.className = 'chat-tree-action danger-action';
  remove.dataset.treeAction = 'delete-chat';
  remove.dataset.chatId = chat.id;
  remove.title = 'Delete chat';
  remove.setAttribute('aria-label', `Delete ${chat.title || 'chat'}`);
  remove.textContent = '×';
  remove.draggable = false;

  row.append(select, rename, remove);
  parent.appendChild(row);
}

/**
 * Creates and appends one folder item and its nested entries to the tree.
 *
 * @param {HTMLElement} parent - Parent DOM element or hierarchy node.
 * @param {Object} folder - Folder passed to this operation.
 * @returns {void} No value.
 */
function appendFolderTreeItem(parent, folder) {
  const node = document.createElement('section');
  node.className = 'chat-folder-node';
  node.dataset.folderId = folder.id;
  node.dataset.dropFolderId = folder.id;

  const heading = document.createElement('div');
  heading.className = 'chat-folder-heading';
  heading.dataset.dragKind = 'folder';
  heading.dataset.dragId = folder.id;
  heading.draggable = true;

  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'chat-folder-toggle';
  toggle.dataset.treeAction = 'toggle-folder';
  toggle.dataset.folderId = folder.id;
  toggle.textContent = collapsedFolders.has(folder.id) ? '▸' : '▾';
  toggle.setAttribute('aria-label', collapsedFolders.has(folder.id) ? 'Expand topic' : 'Collapse topic');
  toggle.draggable = false;

  const name = document.createElement('span');
  name.className = 'chat-folder-name';
  name.textContent = folder.name;
  name.title = `${folder.name} — topic; drag to move; Ctrl/⌘+drop to copy`;

  const createChatButton = document.createElement('button');
  createChatButton.type = 'button';
  createChatButton.className = 'chat-tree-action';
  createChatButton.dataset.treeAction = 'new-chat-in-folder';
  createChatButton.dataset.folderId = folder.id;
  createChatButton.title = 'New chat in this topic';
  createChatButton.setAttribute('aria-label', `New chat in topic ${folder.name}`);
  createChatButton.textContent = '+';
  createChatButton.draggable = false;

  const createFolderButton = document.createElement('button');
  createFolderButton.type = 'button';
  createFolderButton.className = 'chat-tree-action';
  createFolderButton.dataset.treeAction = 'new-folder-in-folder';
  createFolderButton.dataset.folderId = folder.id;
  createFolderButton.title = 'Create subtopic';
  createFolderButton.setAttribute('aria-label', `Create subtopic in ${folder.name}`);
  createFolderButton.textContent = '▣';
  createFolderButton.draggable = false;

  const rename = document.createElement('button');
  rename.type = 'button';
  rename.className = 'chat-tree-action';
  rename.dataset.treeAction = 'rename-folder';
  rename.dataset.folderId = folder.id;
  rename.title = 'Rename topic';
  rename.setAttribute('aria-label', `Rename topic ${folder.name}`);
  rename.textContent = '✎';
  rename.draggable = false;

  const remove = document.createElement('button');
  remove.type = 'button';
  remove.className = 'chat-tree-action danger-action';
  remove.dataset.treeAction = 'delete-folder';
  remove.dataset.folderId = folder.id;
  remove.title = 'Delete topic and its contents';
  remove.setAttribute('aria-label', `Delete topic ${folder.name} and its contents`);
  remove.textContent = '×';
  remove.draggable = false;

  heading.append(toggle, name, createChatButton, createFolderButton, rename, remove);
  node.appendChild(heading);

  const children = document.createElement('div');
  children.className = 'chat-folder-children';
  children.hidden = collapsedFolders.has(folder.id);
  (folder.chats || []).forEach(chat => appendChatTreeItem(children, chat));
  (folder.children || []).forEach(child => appendFolderTreeItem(children, child));
  if (!(folder.chats || []).length && !(folder.children || []).length) {
    const empty = document.createElement('div');
    empty.className = 'chat-tree-empty folder-empty';
    empty.textContent = 'Empty topic — drop chats or topics here';
    children.appendChild(empty);
  }
  node.appendChild(children);
  parent.appendChild(node);
}

/**
 * Renders the chat and folder hierarchy in the sidebar.
 *
 * @param {Object} [data] - Data used to render the selected view.
 * @returns {void} No value.
 */
function renderChatLibrary(data = chatLibrary) {
  if (!chatTreeElement) return;
  chatLibrary = data || {folders: [], root_chats: [], chat_count: 0};
  chatTreeElement.replaceChildren();
  chatTreeElement.dataset.dropFolderId = '';
  if (newChatButton) newChatButton.disabled = isGenerating || switchingChat;
  if (newTopicButton) newTopicButton.disabled = isGenerating || switchingChat;

  const hint = document.createElement('div');
  hint.className = 'chat-tree-drag-hint';
  hint.textContent = 'Drag to move · Ctrl/⌘ + drop to copy';
  chatTreeElement.appendChild(hint);

  const rootSection = document.createElement('section');
  rootSection.className = 'chat-tree-section chat-tree-root-drop';
  rootSection.dataset.dropFolderId = '';
  const rootHeading = document.createElement('div');
  rootHeading.className = 'chat-tree-section-heading';
  rootHeading.textContent = 'Chats';
  rootHeading.dataset.dropFolderId = '';
  rootHeading.title = 'Drop here to move or copy to the root';
  rootSection.appendChild(rootHeading);
  if (chatLibrary.root_chats?.length) {
    chatLibrary.root_chats.forEach(chat => appendChatTreeItem(rootSection, chat));
  } else {
    const empty = document.createElement('div');
    empty.className = 'chat-tree-empty';
    empty.textContent = 'No chats at root — drop here to move items out of topics';
    empty.dataset.dropFolderId = '';
    rootSection.appendChild(empty);
  }
  chatTreeElement.appendChild(rootSection);

  const foldersHeading = document.createElement('div');
  foldersHeading.className = 'chat-tree-section-heading chat-tree-folders-heading';
  foldersHeading.textContent = 'Topics';
  chatTreeElement.appendChild(foldersHeading);

  if (!chatLibrary.folders?.length) {
    const empty = document.createElement('div');
    empty.className = 'chat-tree-empty';
    empty.textContent = 'Create a topic or drop a topic here';
    empty.dataset.dropFolderId = '';
    chatTreeElement.appendChild(empty);
  }
  (chatLibrary.folders || []).forEach(folder => appendFolderTreeItem(chatTreeElement, folder));

  chatTreeElement.querySelectorAll('button').forEach(button => {
    button.disabled = isGenerating || switchingChat;
  });
}

/**
 * Reads an API response and converts unsuccessful responses into clear errors.
 *
 * @param {Response} response - HTTP response returned by the backend.
 * @param {string} fallbackMessage - Readable error text used when the API response has no detail.
 * @returns {Promise<Object>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function readApiJson(response, fallbackMessage) {
  let payload = {};
  let rawBody = '';
  let jsonParsed = false;
  const diagnosticResponse = typeof response.clone === 'function' ? response.clone() : null;
  try {
    payload = await response.json();
    jsonParsed = true;
  } catch (_) {
    if (diagnosticResponse) {
      try { rawBody = (await diagnosticResponse.text()).trim(); } catch (_) { /* retain the HTTP fallback */ }
    }
  }
  if (!jsonParsed && response.ok) {
    const error = new Error(`The server returned a non-JSON response (${response.status}).`);
    error.status = response.status;
    error.diagnosticDetails = rawBody.slice(0, 4000);
    if (typeof appendAppLog === 'function') {
      appendAppLog(
        'API',
        `ERROR: HTTP ${response.status} returned a non-JSON response. Raw response excerpt: ${error.diagnosticDetails || '(empty response)'}`,
        true,
      );
    }
    throw error;
  }
  if (!response.ok) {
    const detail = payload?.detail;
    const validationMessage = Array.isArray(detail) && detail.length
      ? detail.map(item => {
        const location = Array.isArray(item?.loc) ? item.loc.join('.') : 'request';
        return `${location}: ${String(item?.msg || item?.type || 'Invalid value')}`;
      }).join('; ')
      : '';
    const message = (typeof detail === 'string' ? detail : detail?.message)
      || (validationMessage ? `Request validation failed (${response.status}): ${validationMessage}` : '')
      || fallbackMessage || `Request failed (${response.status}).`;
    const error = new Error(message);
    error.status = response.status;
    error.payload = payload;
    if (rawBody) {
      error.diagnosticDetails = rawBody.slice(0, 4000);
      if (typeof appendAppLog === 'function') {
        appendAppLog(
          'API',
          `WARNING: HTTP ${response.status} returned a non-JSON response. Raw response excerpt: ${error.diagnosticDetails}`,
          response.status >= 500,
        );
      }
    }
    throw error;
  }
  return payload;
}

/**
 * Fetches the latest chat library tree and redraws the sidebar.
 *
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function refreshChatLibrary() {
  const response = await fetchWithTimeout('/api/chats');
  chatLibrary = await readApiJson(response, 'Could not load chat library.');
  renderChatLibrary(chatLibrary);
  return chatLibrary;
}

/**
 * Loads the initial chat library and restores the active chat.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function initializeChatLibrary() {
  const url = `/api/chats?legacy_session_id=${encodeURIComponent(legacySessionId)}`;
  const response = await fetchWithTimeout(url);
  chatLibrary = await readApiJson(response, 'Could not initialize chat library.');

  const allChats = flattenChats(chatLibrary);
  let active = allChats.find(chat => chat.id === legacySessionId);
  if (!active) active = allChats[0];
  if (!active) {
    const createResponse = await fetch('/api/chats', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({title: 'New chat'})
    });
    const created = await readApiJson(createResponse, 'Could not create the first chat.');
    active = created.chat;
    chatLibrary = await refreshChatLibrary();
  }

  sessionId = active.id;
  writeBrowserStorage(sessionStorageKey, sessionId);
  renderChatLibrary(chatLibrary);
  await restoreHistory({clear: true});
  await refreshContextStats();
  try {
    await refreshKnowledgeStatus();
    await loadKnowledgeChatState();
  } catch (error) {
    if (knowledgeTreeElement) {
      knowledgeTreeElement.textContent = `Knowledge library unavailable: ${error.message || error}`;
    }
  }
  historyRestored = true;
}

/**
 * Creates a chat in the selected folder and activates it.
 *
 * @param {string} [folderId] - Identifier of the target folder, or null for the root.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function createChat(folderId = null) {
  if (isGenerating || switchingChat) return;
  const response = await fetch('/api/chats', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({folder_id: folderId, title: 'New chat'})
  });
  const result = await readApiJson(response, 'Could not create a new chat.');
  await activateChat(result.chat.id);
  await refreshChatLibrary();
  runtimeElement.textContent = folderId ? 'New chat created in topic.' : 'New chat created.';
}

/**
 * Switches the active session to the selected chat and restores its history.
 *
 * @param {string} chatId - Identifier of the target chat.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function activateChat(chatId) {
  if (!chatId || chatId === sessionId || isGenerating || switchingChat) return;
  switchingChat = true;
  try {
    // Save edits using the current chat's document-inclusion mode before the
    // active session changes and the effective prompt preview is recomputed.
    await persistSystemPrompt();
    sessionId = chatId;
    writeBrowserStorage(sessionStorageKey, sessionId);
    await restoreHistory({clear: true});
    await refreshContextStats();
    if (typeof refreshChatAttachment === 'function') {
      await refreshChatAttachment();
    }
    try {
      await loadKnowledgeChatState();
    } catch (error) {
      if (knowledgeTreeElement) {
        knowledgeTreeElement.textContent = `Could not load this chat's knowledge selection: ${error.message || error}`;
      }
    }
    renderChatLibrary();
    lastKnowledgeRetrievalStatus = '';
    runtimeElement.textContent = '';
    inputElement.focus();
  } finally {
    switchingChat = false;
    renderChatLibrary();
  }
}

/**
 * Renames the specified chat.
 *
 * @param {string} chatId - Identifier of the target chat.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function renameChat(chatId) {
  const chat = findChat(chatId);
  if (!chat) return;
  const name = await promptName('Rename chat', 'Chat name', chat.title || 'New chat');
  if (name === null) return;
  const response = await fetch(`/api/chats/${encodeURIComponent(chatId)}`, {
    method: 'PATCH',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({title: name})
  });
  await readApiJson(response, 'Could not rename chat.');
  await refreshChatLibrary();
}

/**
 * Creates a folder in the selected parent folder.
 *
 * @param {string} [parentId] - Identifier of the parent folder, or null for the root.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function createFolder(parentId = null) {
  const name = await promptName(parentId ? 'New subtopic' : 'New topic', 'Topic name');
  if (name === null) return;
  const response = await fetch('/api/folders', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, parent_id: parentId})
  });
  const result = await readApiJson(response, 'Could not create topic.');
  collapsedFolders.delete(result.folder.id);
  await refreshChatLibrary();
}

/**
 * Renames the specified folder.
 *
 * @param {string} folderId - Identifier of the target folder, or null for the root.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function renameFolder(folderId) {
  const folder = findFolder(folderId);
  if (!folder) return;
  const name = await promptName('Rename topic', 'Topic name', folder.name);
  if (name === null) return;
  const response = await fetch(`/api/folders/${encodeURIComponent(folderId)}`, {
    method: 'PATCH',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name})
  });
  await readApiJson(response, 'Could not rename topic.');
  await refreshChatLibrary();
}

/**
 * Counts chats and nested folders contained by a folder.
 *
 * @param {Object} folder - Folder passed to this operation.
 * @returns {*} Result of the operation.
 */
function countFolderContents(folder) {
  const children = folder.children || [];
  return {
    chats: (folder.chats || []).length + children.reduce(
      (total, child) => total + countFolderContents(child).chats, 0
    ),
    folders: 1 + children.reduce(
      (total, child) => total + countFolderContents(child).folders, 0
    )
  };
}

/**
 * Checks whether a folder subtree contains the specified chat.
 *
 * @param {Object} folder - Folder passed to this operation.
 * @param {string} chatId - Identifier of the target chat.
 * @returns {*} Result of the operation.
 */
function folderContainsChat(folder, chatId) {
  return (folder.chats || []).some(chat => chat.id === chatId)
    || (folder.children || []).some(child => folderContainsChat(child, chatId));
}

/**
 * Selects or creates a replacement chat after the active chat is deleted.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function activateFallbackAfterDeletion() {
  const remaining = flattenChats();
  let target = remaining[0];
  if (!target) {
    const response = await fetch('/api/chats', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({title: 'New chat'})
    });
    const result = await readApiJson(response, 'Could not create a replacement chat.');
    target = result.chat;
    await refreshChatLibrary();
  }
  sessionId = null;
  await activateChat(target.id);
}

/**
 * Deletes the selected chat after confirmation.
 *
 * @param {string} chatId - Identifier of the target chat.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function deleteChat(chatId) {
  const chat = findChat(chatId);
  if (!chat) return;
  if (!window.confirm(`Delete "${chat.title}" and permanently remove its conversation history?`)) return;
  const wasActive = chatId === sessionId;
  const response = await fetch(`/api/chats/${encodeURIComponent(chatId)}`, {method: 'DELETE'});
  await readApiJson(response, 'Could not delete chat.');
  await refreshChatLibrary();
  if (wasActive) await activateFallbackAfterDeletion();
  runtimeElement.textContent = `Deleted chat: ${chat.title}`;
}

/**
 * Deletes the selected folder and its contained chats after confirmation.
 *
 * @param {string} folderId - Identifier of the target folder, or null for the root.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function deleteFolder(folderId) {
  const folder = findFolder(folderId);
  if (!folder) return;
  const counts = countFolderContents(folder);
  const detail = `${counts.folders} topic(s) and ${counts.chats} chat(s)`;
  if (!window.confirm(`Delete topic "${folder.name}" and permanently delete all ${detail} inside it? This cannot be undone.`)) return;
  const activeWasInside = folderContainsChat(folder, sessionId);
  const response = await fetch(`/api/folders/${encodeURIComponent(folderId)}`, {method: 'DELETE'});
  const result = await readApiJson(response, 'Could not delete topic.');
  for (const item of flattenFolders([{...folder}])) collapsedFolders.delete(item.id);
  await refreshChatLibrary();
  if (activeWasInside) await activateFallbackAfterDeletion();
  runtimeElement.textContent = `Deleted ${result.deleted_folders} topic(s) and ${result.deleted_chats} chat(s).`;
}

/**
 * Transfers library item.
 *
 * @param {string} kind - Type of item or operation, such as chat, folder, embedder, or reranker.
 * @param {string} itemId - Identifier of the document or topic being moved.
 * @param {string} targetFolderId - Destination folder identifier, or null for the root.
 * @param {boolean} copy - Whether to copy instead of move.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function transferLibraryItem(kind, itemId, targetFolderId, copy) {
  const itemLabel = kind === 'folder' ? 'topic' : 'chat';
  const movingActiveChat = !copy && kind === 'chat' && itemId === sessionId;
  const sourceFolder = kind === 'folder' ? findFolder(itemId) : null;
  const activeChatInCopiedFolder = copy && kind === 'folder'
    && Boolean(sourceFolder && folderContainsChat(sourceFolder, sessionId));
  const syncingActiveChat = (kind === 'chat' && itemId === sessionId)
    || activeChatInCopiedFolder;
  if (syncingActiveChat && knowledgeChatState && typeof saveKnowledgeChatSettings === 'function') {
    // Persist the active chat before moving/copying its source context. This
    // guarantees that the destination or copied folder receives the latest
    // shared settings rather than an older compatibility snapshot.
    await saveKnowledgeChatSettings({strict: true});
  }
  const response = await fetch('/api/library/transfer', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      kind,
      item_id: itemId,
      target_folder_id: targetFolderId,
      copy_item: copy
    })
  });
  const result = await readApiJson(response, `Could not ${copy ? 'copy' : 'move'} ${itemLabel}.`);
  if (copy && kind === 'folder') {
    const copiedFolder = result.item;
    if (copiedFolder?.id) collapsedFolders.delete(copiedFolder.id);
  }
  await refreshChatLibrary();
  if (movingActiveChat && typeof loadKnowledgeChatState === 'function') {
    // The active chat now resolves either a private context or the destination
    // topic context. Refresh its controls immediately so stale checkboxes cannot
    // overwrite the newly inherited shared settings on the next edit.
    await loadKnowledgeChatState();
  }
  const destination = targetFolderId ? findFolder(targetFolderId)?.name || 'topic' : 'root';
  runtimeElement.textContent = `${copy ? 'Copied' : 'Moved'} ${itemLabel} ${copy ? 'to' : 'into'} ${destination}.`;
}

/**
 * Clears visual drag/drop target indicators from the chat library.
 *
 * @returns {void} No value.
 */
function clearTreeDropHighlights() {
  chatLibraryPanel?.querySelectorAll('.drop-target-active, .dragging-tree-item')
    .forEach(element => element.classList.remove('drop-target-active', 'dragging-tree-item'));
  chatLibraryPanel?.classList.remove('drag-drop-active', 'is-dragging-library-item');
}

