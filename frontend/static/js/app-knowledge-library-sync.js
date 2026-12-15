/**
 * @fileoverview Pure helpers for resolving Knowledge manager library scope and
 * guarding asynchronous tree refresh requests against stale responses.
 */
/**
 * Selects the best initial manager library, respecting deliberate user choice.
 * @param {Object} options - Available libraries and selection preferences.
 * @returns {string} The selected library ID, or an empty string.
 */
function resolveKnowledgeManagerLibraryTarget({
  libraries = [],
  chatLibraryId = '',
  activeLibraryId = '',
  managerLibraryId = '',
  managerLibraryUserSelected = false,
} = {}) {
  const availableIds = new Set(
    (Array.isArray(libraries) ? libraries : [])
      .map(library => String(library?.id || ''))
      .filter(Boolean),
  );
  const candidates = managerLibraryUserSelected
    ? [managerLibraryId, chatLibraryId, activeLibraryId]
    : [chatLibraryId, activeLibraryId, managerLibraryId];
  for (const candidate of candidates) {
    const id = String(candidate || '');
    if (id && availableIds.has(id)) return id;
  }
  return (Array.isArray(libraries) ? libraries : [])
    .map(library => String(library?.id || ''))
    .find(Boolean) || '';
}

/**
 * Determines whether the manager tree needs a refresh for the target library.
 * @param {string} targetLibraryId - Preferred library ID.
 * @param {string} currentTreeLibraryId - Library currently rendered in the tree.
 * @param {boolean} [force=false] - Whether to refresh even when the IDs match.
 * @returns {boolean} True when a refresh is required.
 */
function shouldRefreshKnowledgeManagerTree(targetLibraryId, currentTreeLibraryId, force = false) {
  return Boolean(targetLibraryId) && (Boolean(force) || targetLibraryId !== currentTreeLibraryId);
}

/**
 * Creates a monotonic request gate so stale tree responses cannot win a race.
 * @returns {{begin: function(): number, isCurrent: function(number): boolean, invalidate: function(): number}}
 */
function createKnowledgeManagerTreeRequestGate() {
  let latestRequestId = 0;
  return Object.freeze({
    begin() {
      latestRequestId += 1;
      return latestRequestId;
    },
    isCurrent(requestId) {
      return requestId === latestRequestId;
    },
    invalidate() {
      latestRequestId += 1;
      return latestRequestId;
    },
  });
}
