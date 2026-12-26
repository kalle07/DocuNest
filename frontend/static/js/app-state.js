/**
 * @fileoverview Shared DOM references, application state, dialog state, and third-party renderer configuration.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

const sessionStorageKey = 'local-gguf-chat-session-id';
let browserStorageUnavailable = false;
let browserStorageWarningReported = false;
let browserStorageReportingReady = false;

/** Read browser storage without allowing privacy/security settings to break startup. */
function readBrowserStorage(key) {
  try {
    return window.localStorage.getItem(key);
  } catch (_) {
    browserStorageUnavailable = true;
    return null;
  }
}

/** Persist browser-only state when available; the server remains the source of chat history. */
function writeBrowserStorage(key, value) {
  try {
    window.localStorage.setItem(key, value);
    return true;
  } catch (_) {
    browserStorageUnavailable = true;
    if (browserStorageReportingReady) reportBrowserStorageUnavailable();
    return false;
  }
}

/** Report this persistence limitation once; it is not a chat-generation failure. */
function reportBrowserStorageUnavailable() {
  if (!browserStorageReportingReady || !browserStorageUnavailable || browserStorageWarningReported) return;
  if (typeof appendAppLog !== 'function') return;
  browserStorageWarningReported = true;
  appendAppLog(
    'BROWSER',
    'WARNING: Browser storage is unavailable. Chat history remains server-persisted, but browser-only activity logs may not survive a reload and the previously active chat may need to be selected again.'
  );
}

const legacySessionId = (() => {
  let value = readBrowserStorage(sessionStorageKey);
  if (!value) {
    value = (globalThis.crypto && crypto.randomUUID)
      ? crypto.randomUUID()
      : `session-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    writeBrowserStorage(sessionStorageKey, value);
  }
  return value;
})();
let sessionId = legacySessionId;

const chatElement = document.getElementById('chat');
const messagesElement = document.getElementById('messages');
const chatScrollBottomButton = document.getElementById('chat-scroll-bottom');
const welcomeElement = document.getElementById('welcome');
const formElement = document.getElementById('chat-form');
const inputElement = document.getElementById('message-input');
const sendButton = document.getElementById('send-button');
const stopButton = document.getElementById('stop-button');
const queryExpansionToggle = document.getElementById('query-expansion-toggle');
const queryReviewDialog = document.getElementById('query-review-dialog');
const queryReviewOriginal = document.getElementById('query-review-original');
const queryReviewList = document.getElementById('query-review-list');
const queryReviewStatus = document.getElementById('query-review-status');
const queryReviewRetryButton = document.getElementById('query-review-retry');
const queryReviewSubmitButton = document.getElementById('query-review-submit');
const queryReviewCancelButton = document.getElementById('query-review-cancel');
const queryReviewStopButton = document.getElementById('query-review-stop');
const queryReviewRequestInput = document.getElementById('query-review-request');
const thinkToggle = document.getElementById('think-toggle');
const thinkLabel = document.getElementById('think-label');
const openModelButton = document.getElementById('open-model');
const unloadModelButton = document.getElementById('unload-model');
const toggleSettingsButton = document.getElementById('toggle-settings');
const modelSettingsPanel = document.getElementById('model-settings');
const systemPromptInput = document.getElementById('model-system-prompt');
const resetSystemPromptButton = document.getElementById('reset-system-prompt');
const systemPromptStatus = document.getElementById('system-prompt-status');
const loadSelectedModelButton = document.getElementById('load-selected-model');
const applySuggestedValuesButton = document.getElementById('apply-suggested-values');
const copyRecommendedValuesButton = document.getElementById('copy-recommended-values');
const loadAnalysisCard = document.getElementById('load-analysis-card');
const cancelModelSelectionButton = document.getElementById('cancel-model-selection');
const closeSettingsButton = document.getElementById('close-settings');
const cpuMoeToggle = document.getElementById('setting-cpu-moe');
const mtpToggle = document.getElementById('setting-mtp');
const statusElement = document.getElementById('model-status');
const runtimeElement = document.getElementById('runtime-status');
const speedStatElement = document.getElementById('speed-stat');
const usedStatElement = document.getElementById('used-stat');
const chatLibraryPanel = document.getElementById('chat-library-panel');
const chatTreeElement = document.getElementById('chat-tree');
const newChatButton = document.getElementById('new-chat');
const newTopicButton = document.getElementById('new-topic');
const openKnowledgeButton = document.getElementById('open-knowledge');
const knowledgeDialog = document.getElementById('knowledge-dialog');
const closeKnowledgeButton = document.getElementById('close-knowledge');
const knowledgeTreeElement = document.getElementById('knowledge-tree');
const knowledgeManagerTreeElement = document.getElementById('knowledge-manager-tree');
const knowledgeLibrarySelect = document.getElementById('knowledge-library-select');
const knowledgeManagerLibrarySelect = document.getElementById('knowledge-manage-library-select');
const knowledgeManagerTopicSelect = document.getElementById('knowledge-manage-topic-select');
const ingestLibrarySelect = document.getElementById('ingest-library');
const ingestTopicSelect = document.getElementById('ingest-topic');
const knowledgeEmbedderPath = document.getElementById('knowledge-embedder-path');
const knowledgeEmbedderSelect = document.getElementById('knowledge-embedder-select');
const knowledgeEmbedderDetails = document.getElementById('knowledge-embedder-details');
const knowledgeWizardDialog = document.getElementById('knowledge-library-wizard');
const knowledgeWizardForm = document.getElementById('knowledge-library-wizard-form');
const knowledgeWizardName = document.getElementById('knowledge-wizard-name');
const knowledgeWizardEmbedder = document.getElementById('knowledge-wizard-embedder');
const knowledgeWizardSource = document.getElementById('knowledge-wizard-source');
const knowledgeWizardSourceTree = document.getElementById('knowledge-wizard-source-tree');
const knowledgeWizardNewThemes = document.getElementById('knowledge-wizard-new-themes');
const knowledgeWizardNewFiles = document.getElementById('knowledge-wizard-new-files');
const knowledgeWizardStatus = document.getElementById('knowledge-wizard-status');
const knowledgeRerankerPath = document.getElementById('knowledge-reranker-path');
const knowledgeEmbedderStatus = document.getElementById('knowledge-embedder-status');
const knowledgeRerankerStatus = document.getElementById('knowledge-reranker-status');
const knowledgeJobStatus = document.getElementById('knowledge-job-status');
const knowledgeJobProgress = document.getElementById('knowledge-job-progress');
const knowledgePdfProgressLabel = document.getElementById('knowledge-pdf-progress-label');
const knowledgeEmbeddingProgress = document.getElementById('knowledge-embedding-progress');
const knowledgeEmbeddingProgressLabel = document.getElementById('knowledge-embedding-progress-label');
const knowledgeJobDetails = document.getElementById('knowledge-job-details');
const knowledgeJobDetailsCopyButton = document.getElementById('knowledge-job-details-copy');
const knowledgeLogViewport = document.getElementById('knowledge-log-viewport');
const knowledgeActivityEvents = document.getElementById('knowledge-activity-events');
const knowledgeActivityClearButton = document.getElementById('knowledge-activity-clear');
const KNOWLEDGE_ACTIVITY_STORAGE_KEY = 'invenlens-knowledge-activity-v1';
const KNOWLEDGE_ACTIVITY_MAX_ENTRIES = 1000;
let knowledgeActivityEntries = [];
if (knowledgeLogViewport && knowledgeJobDetails && typeof MutationObserver !== 'undefined') {
  let followKnowledgeLog = true;
  knowledgeLogViewport.addEventListener('scroll', () => {
    const remaining = knowledgeLogViewport.scrollHeight - knowledgeLogViewport.clientHeight - knowledgeLogViewport.scrollTop;
    followKnowledgeLog = remaining < 24;
  });
  const knowledgeLogObserver = new MutationObserver(() => {
    if (knowledgeJobDetailsCopyButton) {
      knowledgeJobDetailsCopyButton.hidden = !String(knowledgeJobDetails.textContent || '').trim();
    }
    if (followKnowledgeLog) knowledgeLogViewport.scrollTop = knowledgeLogViewport.scrollHeight;
  });
  knowledgeLogObserver.observe(knowledgeJobDetails, {childList: true, characterData: true, subtree: true});
  if (knowledgeActivityEvents) {
    knowledgeLogObserver.observe(knowledgeActivityEvents, {childList: true, characterData: true, subtree: true});
  }
  if (knowledgeJobDetailsCopyButton) {
    knowledgeJobDetailsCopyButton.hidden = !String(knowledgeJobDetails.textContent || '').trim();
  }
}

/**
 * Return whether an event belongs in the Knowledge Activity log.
 * Routine progress and successful lifecycle events remain available in the
 * operation status/progress UI, but this log is reserved for diagnostics.
 * @param {*} severity - Backend or frontend event severity.
 * @returns {boolean} True for warnings and errors only.
 */
function isKnowledgeActivityVisible(severity) {
  return ['warning', 'error'].includes(String(severity ?? '').trim().toLowerCase());
}

/**
 * Creates a small copy control for a full, untruncated diagnostic message.
 * @param {string} action - Dataset action used by delegated click handlers.
 * @param {number} index - Message index in its backing array.
 * @param {string} label - Accessible button label.
 * @returns {HTMLButtonElement} Copy control.
 */
function createDiagnosticCopyButton(action, index, label) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'diagnostic-copy-button';
  button.textContent = 'Copy';
  button.dataset[action] = String(index);
  button.title = label;
  button.setAttribute('aria-label', label);
  return button;
}

/** Render stored warnings and errors without interpreting backend text as HTML. */
function renderKnowledgeActivityLog() {
  if (!knowledgeActivityEvents) return;
  knowledgeActivityEvents.replaceChildren();
  knowledgeActivityEntries.forEach((entry, index) => {
    if (!isKnowledgeActivityVisible(entry.severity)) return;
    const row = document.createElement('div');
    row.className = `knowledge-activity-entry is-${entry.severity}`;
    const time = document.createElement('span');
    time.className = 'knowledge-activity-time';
    time.textContent = entry.time;
    const source = document.createElement('span');
    source.className = 'knowledge-activity-source';
    source.textContent = entry.source;
    const message = document.createElement('span');
    message.className = 'knowledge-activity-message';
    message.textContent = entry.message;
    const copyButton = createDiagnosticCopyButton(
      'copyKnowledgeActivityIndex', index, `Copy full ${entry.severity} message`
    );
    row.append(time, source, message, copyButton);
    row.title = entry.message;
    knowledgeActivityEvents.append(row);
  });
}

/**
 * Append a timestamped event to the Knowledge Activity log.
 * @param {'info'|'warning'|'error'} severity - Event severity.
 * @param {string} source - Pipeline or operation name.
 * @param {*} value - Human-readable event message.
 * @param {Object} [metadata] - Optional backend event metadata.
 * @returns {void}
 */
function appendKnowledgeActivityLog(severity, source, value, metadata = {}) {
  const normalizedSeverity = String(severity ?? '').trim().toLowerCase();
  if (!isKnowledgeActivityVisible(normalizedSeverity)) return;
  const message = String(value ?? '').trim();
  if (!message) return;
  const entry = {
    time: metadata.timestamp ? new Date(metadata.timestamp).toLocaleTimeString() : new Date().toLocaleTimeString(),
    source: String(source || 'KNOWLEDGE').slice(0, 22),
    severity: normalizedSeverity,
    message,
    phase: String(metadata.phase || '').slice(0, 80),
    sequence: Number(metadata.sequence || 0),
  };
  const previous = knowledgeActivityEntries[knowledgeActivityEntries.length - 1];
  if (previous && previous.source === entry.source && previous.severity === entry.severity
      && previous.message === entry.message && previous.phase === entry.phase) return;
  knowledgeActivityEntries.push(entry);
  if (knowledgeActivityEntries.length > KNOWLEDGE_ACTIVITY_MAX_ENTRIES) {
    knowledgeActivityEntries.splice(0, knowledgeActivityEntries.length - KNOWLEDGE_ACTIVITY_MAX_ENTRIES);
  }
  try {
    writeBrowserStorage(KNOWLEDGE_ACTIVITY_STORAGE_KEY, JSON.stringify(knowledgeActivityEntries));
  } catch (error) {
    // Keep the current-session log visible even when browser storage is full or disabled.
    console.warn('Could not persist Knowledge Activity log:', error);
  }
  if (knowledgeActivityEvents) {
    // Re-render so each per-entry Copy button always points at the right
    // backing entry after the bounded log removes its oldest item.
    renderKnowledgeActivityLog();
    if (knowledgeLogViewport) knowledgeLogViewport.scrollTop = knowledgeLogViewport.scrollHeight;
  }
}

try {
  const savedActivity = JSON.parse(readBrowserStorage(KNOWLEDGE_ACTIVITY_STORAGE_KEY) || '[]');
  if (Array.isArray(savedActivity)) {
    knowledgeActivityEntries = savedActivity
      .filter(item => item && typeof item.message === 'string'
        && isKnowledgeActivityVisible(item.severity))
      .slice(-KNOWLEDGE_ACTIVITY_MAX_ENTRIES);
    // Remove informational/success entries left by older versions so the
    // persisted log follows the warnings-and-errors-only policy immediately.
    writeBrowserStorage(KNOWLEDGE_ACTIVITY_STORAGE_KEY, JSON.stringify(knowledgeActivityEntries));
  }
} catch (_) {
  knowledgeActivityEntries = [];
}
renderKnowledgeActivityLog();
knowledgeActivityClearButton?.addEventListener('click', () => {
  knowledgeActivityEntries = [];
  renderKnowledgeActivityLog();
  try { window.localStorage.removeItem(KNOWLEDGE_ACTIVITY_STORAGE_KEY); } catch (_) { browserStorageUnavailable = true; reportBrowserStorageUnavailable(); }
});

const knowledgeQueueBody = document.getElementById('knowledge-file-queue');
const knowledgeQueueWrap = document.getElementById('knowledge-file-drop-zone');
const knowledgeQueueSummary = document.getElementById('knowledge-queue-summary');
const nameDialog = document.getElementById('name-dialog');
const nameDialogForm = document.getElementById('name-dialog-form');
const nameDialogTitle = document.getElementById('name-dialog-title');
const nameDialogLabel = document.getElementById('name-dialog-label-text');
const nameDialogInput = document.getElementById('name-dialog-input');
const nameDialogError = document.getElementById('name-dialog-error');
let nameDialogResolve = null;

/**
 * Opens the shared naming dialog and resolves with the entered name.
 *
 * @param {string} title - Dialog title shown to the user.
 * @param {string} label - Human-readable field label.
 * @param {string} [initialValue] - Initial value placed in the input field.
 * @returns {Promise<string|null>} Resolves with the entered name, or null when cancelled.
 */
function promptName(title, label, initialValue = '') {
  if (!nameDialog || !nameDialogForm || !nameDialogInput) return Promise.resolve(null);
  if (nameDialogResolve) finishNameDialog(null);
  nameDialogTitle.textContent = title;
  nameDialogLabel.textContent = label;
  nameDialogInput.value = String(initialValue || '');
  nameDialogError.textContent = '';
  nameDialog.showModal();
  nameDialogInput.focus();
  nameDialogInput.select();
  return new Promise(resolve => { nameDialogResolve = resolve; });
}

/**
 * Closes the naming dialog and resolves its pending result.
 *
 * @param {string|null} value - Value to format, display, or store.
 * @returns {void} No value.
 */
function finishNameDialog(value) {
  if (!nameDialogResolve) return;
  const resolve = nameDialogResolve;
  nameDialogResolve = null;
  nameDialog.close();
  resolve(value);
}

nameDialogForm?.addEventListener('submit', event => {
  event.preventDefault();
  const value = String(nameDialogInput?.value || '').trim();
  if (!value) {
    nameDialogError.textContent = 'Enter a name.';
    nameDialogInput?.focus();
    return;
  }
  finishNameDialog(value);
});
document.getElementById('name-dialog-cancel')?.addEventListener('click', () => finishNameDialog(null));
document.getElementById('name-dialog-close')?.addEventListener('click', () => finishNameDialog(null));
nameDialog?.addEventListener('cancel', event => {
  event.preventDefault();
  finishNameDialog(null);
});
const knowledgeIndexStats = document.getElementById('knowledge-index-stats');
const knowledgeStoragePath = document.getElementById('knowledge-storage-path');
const sourcesDialog = document.getElementById('sources-dialog');
const closeSourcesButton = document.getElementById('close-sources');
const sourcesContentElement = document.getElementById('sources-content');
const sourcesRerankerStatusElement = document.getElementById('sources-reranker-status');
const copyAllSourcesButton = document.getElementById('copy-all-sources');
let activeRetrievedSources = [];
let activeRetrievedSourceInfo = null;

let knowledgeLibraries = [];
let knowledgeEmbedders = []; // Registered GGUF embedding models
let knowledgeWizardNewFilePaths = [];
let knowledgeTree = null; // Active chat library tree
let knowledgeManagerTree = null; // Independently selected management library tree
const knowledgeManagerTreeRequestGate = createKnowledgeManagerTreeRequestGate();
// Expansion state is independent for the sidebar and Library Management tree.
// Topic trees default to expanded; only explicit collapses are stored here.
const collapsedKnowledgeTopics = { chat: new Set(), manager: new Set() };
const knowledgeTreeFilters = { chat: '', manager: '' };
let knowledgeManagerLibraryId = 'default';
// Before the user explicitly chooses a management library, follow the active chat library.
let knowledgeManagerLibraryUserSelected = false;
let knowledgeManagerTopicId = '';
let ingestKnowledgeTree = null;
let knowledgeChatState = null;
let selectedKnowledgePaths = [];
let selectedKnowledgeEntries = [];
let excludedKnowledgePaths = new Set();
let knowledgeEmbedderLoaded = false;
let activeKnowledgeJobId = null;
let activeKnowledgeIngestionOperation = null;
let knowledgeJobRunning = false;
let knowledgeSaveChain = Promise.resolve();
let knowledgeSaveError = null;
let lastKnowledgeRetrievalStatus = '';
let knowledgeStartupPollTimer = null;

let thinkingEnabled = false;
let isGenerating = false;
let pendingQueryExpansion = null;
let queryGenerationActive = false;
let modelReady = false;
let modelContextSize = 0;
let modelLoadStatus = 'unloaded';
let historyRestored = false;
let modelActionPending = false;
let selectedModelPath = null;
let selectedModelInfo = null;
let latestModelLoadReport = null;
let settingsPanelOpen = false;
let chatLibrary = {folders: [], root_chats: [], chat_count: 0};
let switchingChat = false;
const collapsedFolders = new Set();

const STARTUP_POLL_INTERVAL_MS = 1500;
const STATUS_REQUEST_TIMEOUT_MS = 5000;

if (window.marked) {
  marked.setOptions({
    gfm: true,
    breaks: false,
    headerIds: false,
    mangle: false
  });
}



/**
 * Persistent diagnostic log. Routine status updates are ignored; selected context guidance
 * can be stored with neutral informational severity alongside warnings and errors.
 * Only the five most recent entries remain visible and persisted.
 */
const APP_LOG_STORAGE_KEY = 'invenlens-activity-log-v1';
const APP_LOG_MAX_ENTRIES = 5;
const appLogViewport = document.getElementById('app-log-viewport');
const appLogLines = document.getElementById('app-log-lines');
const appLogClearButton = document.getElementById('app-log-clear');
let appLogEntries = [];

/**
 * Renders the persisted activity entries using text nodes only.
 * @returns {void}
 */
function renderAppLog() {
  if (!appLogLines) return;
  appLogLines.replaceChildren();
  appLogEntries.forEach((entry, index) => {
    const row = document.createElement('div');
    row.className = `app-log-entry is-${entry.severity}`;
    row.title = entry.message;
    const time = document.createElement('span');
    time.className = 'app-log-time';
    time.textContent = entry.time;
    const source = document.createElement('span');
    source.className = 'app-log-source';
    source.textContent = entry.source;
    const message = document.createElement('span');
    message.className = 'app-log-message';
    message.textContent = entry.message;
    const copyButton = createDiagnosticCopyButton(
      'copyAppLogIndex', index, `Copy full ${entry.severity} message`
    );
    row.append(time, source, message, copyButton);
    appLogLines.append(row);
  });
  if (appLogViewport) appLogViewport.scrollTop = appLogViewport.scrollHeight;
}

/**
 * Identifies an older expected Plagiarism Check status that was previously
 * misclassified because its wording contained "skipped". It is routine
 * information, not a warning, and should be removed from restored legacy logs.
 * @param {string} message - Status message to inspect.
 * @returns {boolean} True when the message is the legacy informational status.
 */
function isLegacyPlagiarismRetrievalInfo(message) {
  return /^Plagiarism comparison supplied \d+ matching pair\(s\) to the model; normal question-based Knowledge retrieval was skipped\.(?: Generating…)?$/i
    .test(String(message || '').trim());
}

/**
 * Recognizes context-capacity failures that should be shown as neutral guidance.
 * @param {*} message - Backend or frontend message to inspect.
 * @returns {boolean} True when the message describes an exhausted context budget.
 */
function isContextLimitInfoMessage(message) {
  const text = String(message || '');
  return /CHAT_ATTACHMENT_CONTEXT_OVERFLOW|context_length_exceeded|no output space remains|\b(prompt|input)\b.{0,100}\btoo long\b|\b(context|context window|context size|context limit)\b.{0,100}\b(exceed(?:ed|s)?|full|overflow|limit|no room)\b/i.test(text);
}

/**
 * Classifies a status message as an error, warning, or routine information.
 * @param {string} message - Normalized status message.
 * @returns {'error'|'warning'|null} Severity, or null for routine status output.
 */
function classifyAppLogSeverity(message) {
  const text = String(message || '');
  if (isLegacyPlagiarismRetrievalInfo(text) || isContextLimitInfoMessage(text)) return null;
  if (/\b(error|exception|traceback|fatal|failed|failure|could not|cannot|unable to|unhandled|invalid|timed? out|not ready)\b/i.test(text)) {
    return 'error';
  }
  if (/\b(warning|warn|not found|missing|unavailable|does not exist|was skipped|will be skipped|skipped)\b/i.test(text)) {
    return 'warning';
  }
  return null;
}

/**
 * Appends and persists one diagnostic or explicitly informational entry.
 * @param {string} source - UI subsystem that emitted the event.
 * @param {*} value - Status or error value to retain.
 * @param {boolean} [isError=false] - Whether the event is explicitly an error.
 * @param {'info'|'warning'|'error'|null} [severityOverride=null] - Explicit display severity.
 * @returns {void}
 */
function appendAppLog(source, value, isError = false, severityOverride = null) {
  const message = String(value ?? '').trim();
  if (!message || !appLogLines) return;

  const allowedSeverities = ['info', 'warning', 'error'];
  const severity = isError
    ? 'error'
    : (allowedSeverities.includes(severityOverride)
      ? severityOverride
      : classifyAppLogSeverity(message));
  if (!severity) return;

  const entry = {
    time: new Date().toLocaleTimeString(),
    source: String(source || 'APP').slice(0, 20),
    message,
    severity,
    error: severity === 'error',
  };
  appLogEntries.push(entry);
  if (appLogEntries.length > APP_LOG_MAX_ENTRIES) {
    appLogEntries = appLogEntries.slice(-APP_LOG_MAX_ENTRIES);
  }
  try { writeBrowserStorage(APP_LOG_STORAGE_KEY, JSON.stringify(appLogEntries)); }
  catch (_) { /* The visible in-memory log still works when storage is unavailable. */ }
  renderAppLog();
}

/**
 * Captures direct textContent assignments without changing existing status wiring.
 * @param {HTMLElement|null} element - Existing status element.
 * @param {string} source - Activity-log source label.
 * @returns {void}
 */
function captureStatusInAppLog(element, source) {
  if (!element || !window.Node) return;
  const descriptor = Object.getOwnPropertyDescriptor(Node.prototype, 'textContent');
  if (!descriptor?.get || !descriptor?.set) return;
  Object.defineProperty(element, 'textContent', {
    configurable: true,
    enumerable: descriptor.enumerable,
    get() { return descriptor.get.call(this); },
    set(value) {
      const previousMessage = String(descriptor.get.call(this) ?? '').trim();
      descriptor.set.call(this, value);
      const message = String(value ?? '').trim();
      // /api/status is polled repeatedly. Reassigning the same persistent
      // load_error is not a new event and must not add another log row.
      if (message && message !== previousMessage) appendAppLog(source, message);
    },
  });
}

try {
  const storedLog = JSON.parse(readBrowserStorage(APP_LOG_STORAGE_KEY) || '[]');
  if (Array.isArray(storedLog)) {
    appLogEntries = storedLog
      .filter(item => item && typeof item.message === 'string'
        && item.source !== 'KNOWLEDGE DETAIL'
        && !isLegacyPlagiarismRetrievalInfo(item.message))
      .map(item => {
        const severity = item.error ? 'error'
          : (['info', 'warning', 'error'].includes(item.severity)
            ? item.severity : classifyAppLogSeverity(item.message));
        return ['info', 'warning', 'error'].includes(severity)
          ? {...item, severity, error: severity === 'error'}
          : null;
      })
      .filter(Boolean)
      .slice(-APP_LOG_MAX_ENTRIES);
  }
} catch (_) {
  appLogEntries = [];
}
try { writeBrowserStorage(APP_LOG_STORAGE_KEY, JSON.stringify(appLogEntries)); }
catch (_) { /* The visible in-memory log still works when storage is unavailable. */ }
renderAppLog();
[
  ['runtime-status', 'CHAT'],
  ['knowledge-job-status', 'KNOWLEDGE'],
  ['knowledge-embedder-status', 'EMBEDDER'],
  ['knowledge-reranker-status', 'RERANKER'],
  ['knowledge-maintenance-status', 'STORAGE'],
].forEach(([id, source]) => captureStatusInAppLog(document.getElementById(id), source));
browserStorageReportingReady = true;
reportBrowserStorageUnavailable();

/**
 * Copies one complete diagnostic message from its backing entry array.
 * @param {Array<Object>} entries - Diagnostic entries.
 * @param {number|string} index - Selected entry index.
 * @param {HTMLButtonElement} button - Copy control receiving feedback.
 * @returns {Promise<void>} Resolves after the copy attempt.
 */
async function copyDiagnosticEntry(entries, index, button) {
  const entry = entries[Number(index)];
  if (!entry || !button) return;
  try {
    await copyTextToClipboard(entry.message);
    showCopiedFeedback(button);
  } catch (error) {
    button.title = `Copy failed: ${error.message || error}`;
    console.warn('Could not copy diagnostic message:', error);
  }
}

appLogLines?.addEventListener('click', event => {
  const button = event.target.closest('[data-copy-app-log-index]');
  if (!button) return;
  copyDiagnosticEntry(appLogEntries, button.dataset.copyAppLogIndex, button);
});

knowledgeActivityEvents?.addEventListener('click', event => {
  const button = event.target.closest('[data-copy-knowledge-activity-index]');
  if (!button) return;
  copyDiagnosticEntry(knowledgeActivityEntries, button.dataset.copyKnowledgeActivityIndex, button);
});

knowledgeJobDetailsCopyButton?.addEventListener('click', async () => {
  const message = String(knowledgeJobDetails?.textContent || '');
  if (!message.trim()) return;
  try {
    await copyTextToClipboard(message);
    showCopiedFeedback(knowledgeJobDetailsCopyButton);
  } catch (error) {
    knowledgeJobDetailsCopyButton.title = `Copy failed: ${error.message || error}`;
    console.warn('Could not copy Knowledge details:', error);
  }
});

appLogClearButton?.addEventListener('click', () => {
  appLogEntries = [];
  renderAppLog();
  try { window.localStorage.removeItem(APP_LOG_STORAGE_KEY); } catch (_) { browserStorageUnavailable = true; reportBrowserStorageUnavailable(); }
});

window.addEventListener('error', event => {
  appendAppLog('JS ERROR', `${event.message || 'Unhandled browser error'}${event.filename ? ` · ${event.filename}:${event.lineno || 0}` : ''}`, true);
});
window.addEventListener('unhandledrejection', event => {
  const reason = event.reason?.message || event.reason || 'Unhandled promise rejection';
  appendAppLog('PROMISE ERROR', reason, true);
});
