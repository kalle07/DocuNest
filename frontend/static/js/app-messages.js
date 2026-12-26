/**
 * @fileoverview Chat message rendering, per-message controls, source display, and clipboard helpers.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

/**
 * Creates and appends a chat message with its controls and optional source metadata.
 *
 * @param {string} role - Chat message role, normally user or assistant.
 * @param {string} [initialText] - Initial message text.
 * @param {number} [index] - Zero-based position in the relevant message or source list.
 * @param {Object} [options] - Optional configuration values.
 * @returns {*} Result of the operation.
 */
function addMessage(role, initialText = '', index = null, {pending = false, sources = [], sourceInfo = null, stats = null, thinking = '', plagiarismFindings = null} = {}) {
  welcomeElement.hidden = true;
  const row = document.createElement('article');
  row.className = `message-row ${role}`;
  row.dataset.messageIndex = String(index ?? messagesElement.children.length);

  const header = document.createElement('div');
  header.className = 'message-header';
  const label = document.createElement('div');
  label.className = 'message-label';
  label.textContent = role === 'user' ? 'You' : 'Assistant';
  header.append(label);

  const body = document.createElement('div');
  body.className = 'message-body';

  let thinkingElement = null;
  let thinkingContent = null;
  if (role === 'assistant') {
    thinkingElement = document.createElement('details');
    thinkingElement.className = 'message-thinking';
    thinkingElement.hidden = true;
    const summary = document.createElement('summary');
    summary.textContent = 'Thinking…';
    summary.setAttribute('aria-label', 'Expand or collapse model thinking');
    thinkingContent = document.createElement('div');
    thinkingContent.className = 'message-thinking-content';
    thinkingElement.append(summary, thinkingContent);
    body.appendChild(thinkingElement);
  }

  const content = document.createElement('div');
  content.className = 'message-content';
  body.appendChild(content);

  const statsElement = document.createElement('div');
  statsElement.className = 'message-stats';
  statsElement.hidden = true;
  statsElement.setAttribute('aria-label', 'Generation statistics');
  if (role === 'assistant') body.appendChild(statsElement);

  const actions = document.createElement('div');
  actions.className = 'message-actions';
  const actionIcons = {
    sources: {
      label: 'View retrieved snippets',
      svg: '<path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H20v16H6.5A2.5 2.5 0 0 0 4 20.5z"></path><path d="M4 4.5v16M8 6h8M8 10h8"></path>'
    },
    copy: {
      label: 'Copy',
      svg: '<rect x="9" y="9" width="11" height="11" rx="2"></rect><path d="M15 5V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h1"></path>'
    },
    edit: {
      label: 'Edit',
      svg: '<path d="M12 20h9"></path><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L8 18l-4 1 1-4Z"></path>'
    },
    delete: {
      label: 'Delete',
      svg: '<path d="M3 6h18"></path><path d="M8 6V4h8v2"></path><path d="m19 6-1 14H6L5 6"></path><path d="M10 11v5M14 11v5"></path>'
    },
    send: {
      label: 'Send',
      svg: '<path d="M22 2 11 13"></path><path d="m22 2-7 20-4-9-9-4Z"></path>'
    },
    repeat: {
      label: 'Repeat',
      svg: '<path d="m17 2 4 4-4 4"></path><path d="M3 11V9a3 3 0 0 1 3-3h15"></path><path d="m7 22-4-4 4-4"></path><path d="M21 13v2a3 3 0 0 1-3 3H3"></path>'
    }
  };
  for (const [action, icon] of Object.entries(actionIcons)) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `message-action message-action-${action}`;
    button.dataset.messageAction = action;
    button.title = `${icon.label} message`;
    button.setAttribute('aria-label', `${icon.label} message`);
    button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">${icon.svg}</svg>`;
    button.disabled = pending;
    button.hidden = (action === 'repeat' || action === 'sources') && role !== 'assistant';
    if (action === 'sources') {
      button.hidden = role !== 'assistant' || !(sources || []).length;
    }
    actions.appendChild(button);
  }

  row.append(header, body, actions);
  messagesElement.appendChild(row);

  const message = {
    row, body, content, statsElement, thinkingElement, thinkingContent,
    text: initialText, thinkingText: String(thinking || ''), role,
    index: Number(row.dataset.messageIndex), pending, sources: sources || [], sourceInfo, stats: null,
    plagiarismFindings: null, plagiarismElement: null
  };
  row._message = message;
  if (role === 'assistant' && stats) setMessageStats(message, stats);
  if (role === 'assistant' && plagiarismFindings) {
    setMessagePlagiarismFindings(message, plagiarismFindings);
  }
  if (role === 'assistant' && message.thinkingText) {
    updateMessageThinking(message, message.thinkingText, true);
  }
  updateMessage(message, false);
  scrollToBottom();
  return message;
}

/**
 * Displays or updates the separate, collapsible model-thinking section.
 *
 * @param {Object} message - Assistant message record being processed.
 * @param {string} text - Full reasoning text received so far.
 * @param {boolean} finished - Whether reasoning generation has finished.
 * @returns {void}
 */
function updateMessageThinking(message, text, finished = false) {
  if (!message?.thinkingElement || !message.thinkingContent) return;
  message.thinkingText = String(text || '');
  if (!message.thinkingText.trim()) {
    if (finished) message.thinkingElement.hidden = true;
    return;
  }

  message.thinkingElement.hidden = false;
  message.thinkingElement.classList.toggle('is-pending', !finished);
  if (!window.marked || !window.DOMPurify) {
    message.thinkingContent.textContent = message.thinkingText;
  } else {
    message.thinkingContent.innerHTML = markdownWithMath(message.thinkingText);
    highlightCode(message.thinkingContent);
    if (finished) typesetMath(message.thinkingContent);
  }
  scrollToBottom();
}

/** Shows the compact Thinking… bubble while waiting for reasoning tokens. */
function showMessageThinkingPlaceholder(message, enabled) {
  if (!message?.thinkingElement) return;
  message.thinkingElement.hidden = !enabled;
  message.thinkingElement.classList.toggle('is-pending', Boolean(enabled));
}

/**
 * Updates token usage and generation speed displayed for a message.
 *
 * @param {Object} message - Chat message record being processed.
 * @param {Object} stats - Token and generation statistics for the message.
 * @returns {void} No value.
 */
function setMessageStats(message, stats) {
  if (!message || message.role !== 'assistant' || !message.statsElement) return;
  const normalized = stats && typeof stats === 'object' ? stats : null;
  message.stats = normalized;
  if (!normalized) {
    message.statsElement.hidden = true;
    message.statsElement.textContent = '';
    return;
  }

  const speed = Number(normalized.speed_tokens_per_second);
  const left = Math.max(0, Number(normalized.context_left) || 0);
  const contextSize = Math.max(0, Number(normalized.context_size) || 0);
  const percentLeft = contextSize > 0 ? Math.round((left / contextSize) * 100) : 0;
  const isEstimate = normalized.context_is_estimate ?? normalized.context_prompt_is_estimate;
  const estimatePrefix = isEstimate ? '~' : '';
  const speedText = Number.isFinite(speed) ? `${speed.toFixed(2)} tok/s` : '— tok/s';
  message.statsElement.textContent =
    `${speedText} · ${estimatePrefix}${formatTokenCount(left)} tokens left (${percentLeft}%)`;
  message.statsElement.hidden = false;
}

/**
 * Updates a message body after streaming or editing.
 *
 * @param {Object} message - Chat message record being processed.
 * @param {boolean} finished - Whether message generation has completed.
 * @returns {void} No value.
 */
function updateMessage(message, finished) {
  if (!window.marked || !window.DOMPurify) {
    message.content.textContent = message.text;
    scrollToBottom();
    return;
  }
  message.content.innerHTML = markdownWithMath(message.text);
  highlightCode(message.content);
  if (finished) typesetMath(message.content);
  scrollToBottom();
}

/**
 * Synchronizes message action visibility with the message state.
 *
 * @param {Object} message - Chat message record being processed.
 * @returns {void} No value.
 */
function syncMessageActionVisibility(message) {
  const sourcesButton = message.row.querySelector('[data-message-action="sources"]');
  if (sourcesButton) sourcesButton.hidden = message.role !== 'assistant' || message.sources.length === 0;
  const repeatButton = message.row.querySelector('[data-message-action="repeat"]');
  if (repeatButton) repeatButton.hidden = message.role !== 'assistant';
}

/**
 * Attaches retrieved document passages to an assistant message.
 *
 * @param {Object} message - Chat message record being processed.
 * @param {Array<*>} sources - Retrieved document passages associated with the message.
 * @returns {void} No value.
 */
function setMessageSources(message, sources, sourceInfo = null) {
  message.sources = Array.isArray(sources) ? sources.filter(item => item && typeof item === 'object') : [];
  message.sourceInfo = sourceInfo && typeof sourceInfo === 'object' ? sourceInfo : null;
  syncMessageActionVisibility(message);
  const button = message.row.querySelector('[data-message-action="sources"]');
  if (button) button.title = `View ${message.sources.length} retrieved snippet${message.sources.length === 1 ? '' : 's'}`;
}

/**
 * Formats source metadata for a semantic-similarity result.
 *
 * @param {Object|null} source - Source passage metadata.
 * @returns {string} Readable source location.
 */
function formatPlagiarismSourceLocation(source) {
  const parts = [String(source?.source || 'Unknown document')];
  if (source?.page_start !== null && source?.page_start !== undefined) {
    parts.push(source.page_end && source.page_end !== source.page_start
      ? `pages ${source.page_start}–${source.page_end}` : `page ${source.page_start}`);
  }
  if (source?.chunk_index !== null && source?.chunk_index !== undefined) {
    parts.push(`chunk ${Number(source.chunk_index) + 1}`);
  }
  if (source?.char_start !== null && source?.char_start !== undefined
      && source?.char_end !== null && source?.char_end !== undefined
      && Number.isFinite(Number(source.char_start)) && Number.isFinite(Number(source.char_end))) {
    parts.push(`chars ${Number(source.char_start)}–${Number(source.char_end)}`);
  }
  return parts.join(' · ');
}

/**
 * Formats pair-level ranking metadata consistently in the UI and clipboard output.
 *
 * @param {Object} pair - Similarity pair.
 * @param {number} index - Zero-based pair position.
 * @returns {string} Pair heading and available ranking metrics.
 */
function plagiarismPairMetadata(pair, index) {
  const metadata = [`Pair ${Number(pair?.rank) > 0 ? Number(pair.rank) : index + 1}`];
  if (Number.isInteger(Number(pair?.embedder_rank)) && Number(pair.embedder_rank) > 0) {
    metadata.push(`Embedder #${Number(pair.embedder_rank)}`);
  }
  if (Number.isInteger(Number(pair?.reranker_rank)) && Number(pair.reranker_rank) > 0) {
    metadata.push(`Reranker #${Number(pair.reranker_rank)}`);
  }
  for (const [key, label] of [
    ['cosine_distance', 'cosine distance'],
    ['cosine_similarity', 'similarity'],
    ['reranker_score', 'reranker score']
  ]) {
    const value = pair?.[key];
    if (value !== null && value !== undefined && Number.isFinite(Number(value))) {
      metadata.push(`${label} ${Number(value).toFixed(3)}`);
    }
  }
  return metadata.join(' · ');
}

/**
 * Creates plain sequential text for one matching pair (not a table or Markdown table).
 *
 * @param {Object} pair - Similarity pair.
 * @param {number} index - Zero-based pair position.
 * @returns {string} Copy-ready pair text.
 */
function plagiarismPairTextForClipboard(pair, index) {
  const document1 = pair?.document_1 || {};
  const document2 = pair?.document_2 || {};
  return [
    plagiarismPairMetadata(pair, index),
    `Document 1: ${formatPlagiarismSourceLocation(document1)}`,
    String(document1.text || ''),
    '',
    `Document 2: ${formatPlagiarismSourceLocation(document2)}`,
    String(document2.text || '')
  ].join('\n');
}

/**
 * Returns the optional reranker fallback note used by the UI and copy output.
 *
 * @param {Object} result - Plagiarism comparison result.
 * @returns {string} Empty when no note is required.
 */
function plagiarismScoreNote(result) {
  if (result?.reranker_state === 'not_loaded') {
    return 'The reranker was requested but is unavailable. Pairs were ranked by cosine distance; the minimum reranker score was not applied.';
  }
  if (result?.reranker_state === 'failed_cosine_fallback') {
    return 'The reranker could not score these pairs. The comparison completed using cosine distance instead; the minimum reranker score was not applied.';
  }
  return '';
}

/**
 * Formats the complete plagiarism result as ordinary sequential text for copying.
 *
 * @param {Object} result - Plagiarism comparison result.
 * @returns {string} Complete copy-ready result.
 */
function plagiarismResultTextForClipboard(result) {
  const pairs = Array.isArray(result?.pairs) ? result.pairs : [];
  const summary = `${pairs.length} matching passage pair${pairs.length === 1 ? '' : 's'} · compared ${Number(result?.selected_document_count || 0)} enabled documents`;
  const blocks = [
    'The following very similar sources of text were found.',
    summary,
    plagiarismScoreNote(result),
    pairs.map((pair, index) => plagiarismPairTextForClipboard(pair, index))
      .join('\n\n' + '─'.repeat(56) + '\n\n')
  ];
  return blocks.filter(Boolean).join('\n\n');
}

/**
 * Adds safe clipboard behavior to a plagiarism copy button.
 *
 * @param {HTMLButtonElement} button - Button receiving the click handler.
 * @param {() => string} getText - Returns the content to copy.
 * @returns {void}
 */
function wirePlagiarismCopyButton(button, getText) {
  button.addEventListener('click', async event => {
    event.preventDefault();
    event.stopPropagation();
    try {
      await copyTextToClipboard(getText());
      showCopiedFeedback(button);
    } catch (error) {
      console.warn('Could not copy plagiarism comparison result:', error);
      if (typeof showAppToast === 'function') showAppToast('Could not copy the plagiarism result.');
    }
  });
}

/**
 * Adds safe inline highlights for matching phrase ranges returned by the backend.
 *
 * @param {HTMLElement} element - Passage container.
 * @param {string} rawText - Original unmodified passage text.
 * @param {Array<{start: number, end: number}>} ranges - Character ranges to highlight.
 * @returns {number} Number of highlighted phrases.
 */
function renderPlagiarismPhraseHighlights(element, rawText, ranges) {
  const text = String(rawText || '');
  const validRanges = (Array.isArray(ranges) ? ranges : [])
    .map(range => ({
      start: Number(range?.start),
      end: Number(range?.end),
    }))
    .filter(range => Number.isInteger(range.start)
      && Number.isInteger(range.end)
      && range.start >= 0
      && range.end > range.start
      && range.end <= text.length)
    .sort((left, right) => left.start - right.start || left.end - right.end);

  let cursor = 0;
  let highlightedCount = 0;
  for (const range of validRanges) {
    if (range.start < cursor) continue;
    if (range.start > cursor) {
      element.appendChild(document.createTextNode(text.slice(cursor, range.start)));
    }
    const mark = document.createElement('mark');
    mark.className = 'message-plagiarism-match';
    mark.textContent = text.slice(range.start, range.end);
    mark.title = 'Matching phrase (at least five consecutive words)';
    element.appendChild(mark);
    cursor = range.end;
    highlightedCount += 1;
  }
  if (cursor < text.length || highlightedCount === 0) {
    element.appendChild(document.createTextNode(text.slice(cursor)));
  }
  return highlightedCount;
}

/**
 * Renders UI-generated semantic similarity findings above the assistant response.
 * The result panel mirrors the Thinking disclosure and starts collapsed.
 *
 * @param {Object} message - Assistant message record being processed.
 * @param {Object|null} findings - Pairwise semantic comparison results.
 * @returns {void}
 */
function setMessagePlagiarismFindings(message, findings) {
  if (!message?.body) return;
  message.plagiarismFindings = findings && typeof findings === 'object' ? findings : null;
  if (message.plagiarismElement) {
    message.plagiarismElement.remove();
    message.plagiarismElement = null;
  }
  if (!message.plagiarismFindings) return;

  const result = message.plagiarismFindings;
  const state = String(result.state || '');
  if (!['matches_found', 'no_matches', 'requires_two_documents', 'no_indexed_chunks'].includes(state)) return;

  const section = document.createElement('details');
  section.className = 'message-thinking message-plagiarism-findings';
  section.open = false;

  const summary = document.createElement('summary');
  summary.setAttribute('aria-label', 'Expand or collapse plagiarism comparison results');
  const title = document.createElement('span');
  title.className = 'message-plagiarism-title';
  if (state === 'matches_found') {
    title.textContent = 'The following very similar sources of text were found.';
  } else if (state === 'requires_two_documents') {
    title.textContent = 'Plagiarism Check requires at least two enabled documents.';
  } else if (state === 'no_indexed_chunks') {
    title.textContent = 'Plagiarism Check could not find two documents with ready indexed chunks.';
  } else {
    title.textContent = 'No very similar sources of text were found within the configured thresholds.';
  }
  summary.appendChild(title);

  const pairs = Array.isArray(result.pairs) ? result.pairs : [];
  if (state === 'matches_found') {
    const count = document.createElement('span');
    count.className = 'message-plagiarism-summary';
    count.textContent = `${pairs.length} matching passage pair${pairs.length === 1 ? '' : 's'} · compared ${Number(result.selected_document_count || 0)} enabled documents`;
    summary.appendChild(count);
  }
  section.appendChild(summary);

  const content = document.createElement('div');
  content.className = 'message-thinking-content message-plagiarism-content';

  const scoreNote = plagiarismScoreNote(result);
  if (scoreNote) {
    const note = document.createElement('p');
    note.className = 'message-plagiarism-score-note';
    note.textContent = scoreNote;
    content.appendChild(note);
  }

  if (pairs.length) {
    const hasPhraseHighlights = pairs.some(pair => {
      const ranges = pair?.phrase_highlights || {};
      return (Array.isArray(ranges.document_1) && ranges.document_1.length > 0)
        || (Array.isArray(ranges.document_2) && ranges.document_2.length > 0);
    });
    if (hasPhraseHighlights) {
      const highlightNote = document.createElement('p');
      highlightNote.className = 'message-plagiarism-score-note message-plagiarism-highlight-note';
      highlightNote.textContent = 'Matching phrases of at least five consecutive words are highlighted.';
      content.appendChild(highlightNote);
    }

    const actions = document.createElement('div');
    actions.className = 'message-plagiarism-actions';
    const copyAllButton = document.createElement('button');
    copyAllButton.type = 'button';
    copyAllButton.className = 'secondary-button message-plagiarism-copy-button';
    copyAllButton.textContent = 'Copy whole result';
    copyAllButton.title = 'Copy all matching passage pairs as plain text';
    copyAllButton.setAttribute('aria-label', 'Copy whole plagiarism comparison result');
    wirePlagiarismCopyButton(copyAllButton, () => plagiarismResultTextForClipboard(result));
    actions.appendChild(copyAllButton);
    content.appendChild(actions);

    pairs.forEach((pair, index) => {
      const group = document.createElement('div');
      group.className = 'message-plagiarism-pair';

      const header = document.createElement('div');
      header.className = 'message-plagiarism-pair-header';
      const heading = document.createElement('div');
      heading.className = 'message-plagiarism-pair-heading';
      heading.textContent = plagiarismPairMetadata(pair, index);

      const copyPairButton = document.createElement('button');
      copyPairButton.type = 'button';
      copyPairButton.className = 'secondary-button message-plagiarism-copy-button';
      copyPairButton.textContent = 'Copy pair';
      copyPairButton.title = `Copy pair ${index + 1} as plain text`;
      copyPairButton.setAttribute('aria-label', `Copy pair ${index + 1}`);
      wirePlagiarismCopyButton(copyPairButton, () => plagiarismPairTextForClipboard(pair, index));
      header.append(heading, copyPairButton);
      group.appendChild(header);

      const sources = document.createElement('div');
      sources.className = 'message-plagiarism-pair-sources';
      const phraseHighlights = pair.phrase_highlights || {};
      [
        {source: pair.document_1, ranges: phraseHighlights.document_1},
        {source: pair.document_2, ranges: phraseHighlights.document_2},
      ].forEach(({source, ranges}) => {
        const side = document.createElement('div');
        side.className = 'message-plagiarism-side';
        const sourceLabel = document.createElement('div');
        sourceLabel.className = 'message-plagiarism-source';
        sourceLabel.textContent = formatPlagiarismSourceLocation(source);
        const passage = document.createElement('div');
        passage.className = 'message-plagiarism-text';
        renderPlagiarismPhraseHighlights(passage, source?.text || '', ranges);
        side.append(sourceLabel, passage);
        sources.appendChild(side);
      });
      group.appendChild(sources);
      content.appendChild(group);
    });
  }

  section.appendChild(content);
  message.body.insertBefore(section, message.body.firstChild);
  message.plagiarismElement = section;
}

/**
 * Returns the reranker state shown with retrieved source metadata.
 *
 * @param {Object|null} sourceInfo - Retrieval diagnostics associated with the source list.
 * @returns {{label: string, copyText: string}|null} Human-readable reranker status.
 */
function getSourceRerankerStatus(sourceInfo) {
  const state = String(sourceInfo?.reranker_state || '').toLowerCase();
  if (state === 'used') {
    return {label: 'Reranker: ENABLED — used for this retrieval', copyText: 'Reranker: ENABLED (used)'};
  }
  if (state === 'disabled') {
    return {label: 'Reranker: DISABLED — vector ranking used', copyText: 'Reranker: DISABLED (vector ranking used)'};
  }
  if (state === 'not_loaded') {
    return {label: 'Reranker: REQUESTED, BUT NOT LOADED — vector ranking used', copyText: 'Reranker: REQUESTED, BUT NOT LOADED (vector ranking used)'};
  }
  if (state === 'not_run') {
    return {label: 'Reranker: NOT RUN', copyText: 'Reranker: NOT RUN'};
  }
  return null;
}

/**
 * Formats one retrieved source record for copying.
 *
 * @param {Object} source - Source text or source record being processed.
 * @param {number} index - Zero-based position in the relevant message or source list.
 * @returns {string} Result of the operation.
 */
function sourceTextForClipboard(source, index) {
  const filename = source.source || source.filename || source.file_name || `Document ${index + 1}`;
  const page = source.page_start
    ? (source.page_end && source.page_end !== source.page_start
      ? `Pages ${source.page_start}–${source.page_end}` : `Page ${source.page_start}`)
    : 'Text source';
  const chunkSize = Number.isFinite(Number(source.chunk_size)) && Number(source.chunk_size) > 0
    ? `Chunk size: ${Number(source.chunk_size)}` : '';
  const hasRerankScore = source.rerank_score !== null && source.rerank_score !== undefined
    && Number.isFinite(Number(source.rerank_score));
  const existingScore = hasRerankScore
    ? `Rerank score: ${Number(source.rerank_score).toFixed(3)}`
    : (source.distance !== null && source.distance !== undefined
      && Number.isFinite(Number(source.distance))
      ? `Vector distance: ${Number(source.distance).toFixed(3)}` : '');
  const rerankerStatus = getSourceRerankerStatus(activeRetrievedSourceInfo)?.copyText
    || 'Reranker: status not recorded';
  const queryDetails = Array.isArray(source.query_rank_details)
    ? source.query_rank_details
      .filter(item => Number.isInteger(Number(item?.query_index)))
      .sort((left, right) => Number(left.query_index) - Number(right.query_index))
    : [];
  const legacyQueryRanks = Array.isArray(source.embedding_query_ranks)
    ? source.embedding_query_ranks
      .filter(item => Number.isInteger(Number(item?.query_index)) && Number.isInteger(Number(item?.rank)))
      .sort((left, right) => Number(left.query_index) - Number(right.query_index))
    : [];
  const formatQueryDetail = item => {
    const parts = [];
    if (Number.isInteger(Number(item.embedding_rank)) && Number(item.embedding_rank) > 0) {
      parts.push(`Embedder #${Number(item.embedding_rank)}`);
    }
    if (Number.isInteger(Number(item.rerank_rank)) && Number(item.rerank_rank) > 0) {
      parts.push(`Reranker #${Number(item.rerank_rank)}`);
    }
    if (item.rerank_score !== null && item.rerank_score !== undefined
        && Number.isFinite(Number(item.rerank_score))) {
      parts.push(`score ${Number(item.rerank_score).toFixed(3)}`);
    }
    const queryLabel = Number(item.query_count) > 1
      ? `Q${item.query_index}/${item.query_count}` : `Q${item.query_index}`;
    return `${queryLabel}: ${parts.join(' · ') || 'rank unavailable'}${item.query ? ` — ${item.query}` : ''}`;
  };
  const totalQueryCount = queryDetails.reduce(
    (maximum, item) => Math.max(maximum, Number(item.query_count) || 0), 0
  );
  const showPerQueryDetails = totalQueryCount > 1 || queryDetails.length > 1;
  const perQueryLines = showPerQueryDetails
    ? queryDetails.map(formatQueryDetail)
    : (legacyQueryRanks.length > 1
      ? [`Per-query embedder ranks: ${legacyQueryRanks.map(item => `Q${item.query_index} #${item.rank}`).join(', ')}`]
      : []);
  const embeddingRank = !showPerQueryDetails
    && Number.isInteger(Number(source.embedding_rank)) && Number(source.embedding_rank) > 0
    ? `Embedder rank: #${Number(source.embedding_rank)}` : '';
  const rerankerRank = !showPerQueryDetails
    && Number.isInteger(Number(source.rerank_rank)) && Number(source.rerank_rank) > 0
    ? `Reranker rank: #${Number(source.rerank_rank)}` : '';
  const score = showPerQueryDetails ? '' : existingScore;
  const passage = source.text || source.snippet_text || '';
  const contextGroupRank = Number.isInteger(Number(source.context_group_rank))
    && Number(source.context_group_rank) > 0
    ? `Final passage group: #${Number(source.context_group_rank)}` : '';
  const contextGroupScore = source.context_group_score !== null && source.context_group_score !== undefined
    && Number.isFinite(Number(source.context_group_score))
    ? `Group priority score: ${Number(source.context_group_score).toFixed(3)}` : '';
  const mergedWith = Array.isArray(source.merged_with) && source.merged_with.length
    ? `Merged with: ${source.merged_with.map(item => {
      const peer = Number(item?.source_index);
      return Number.isInteger(peer) && peer > 0 ? `Source ${peer}` : '';
    }).filter(Boolean).join(', ')}` : '';
  return [`Source ${index + 1}`, `File: ${filename}`, page, chunkSize,
    contextGroupRank, contextGroupScore, mergedWith, rerankerStatus,
    ...perQueryLines, embeddingRank, rerankerRank, score, '', passage]
    .filter((line, lineIndex, lines) => line !== '' || (lineIndex > 0 && lines[lineIndex - 1] !== ''))
    .join('\n');
}

/**
 * Copies text to the clipboard using the supported browser clipboard path.
 *
 * @param {string} text - Text to copy, display, or process.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function copyTextToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch (error) {
      console.warn('Clipboard API failed; trying the compatibility copy path:', error);
    }
  }

  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.opacity = '0';
  textarea.style.pointerEvents = 'none';
  document.body.appendChild(textarea);
  textarea.select();
  const copied = document.execCommand('copy');
  textarea.remove();
  if (!copied) throw new Error('The browser did not allow copying to the clipboard.');
}

/**
 * Shows temporary visual feedback after a successful copy operation.
 *
 * @param {HTMLElement} button - Button element receiving the action or feedback.
 * @returns {void} No value.
 */
function showCopiedFeedback(button) {
  if (!button) return;
  const originalTitle = button.dataset.originalTitle || button.title || 'Copy';
  button.dataset.originalTitle = originalTitle;
  button.classList.add('is-copied');
  button.title = 'Copied';
  button.setAttribute('aria-label', 'Copied');
  window.setTimeout(() => {
    button.classList.remove('is-copied');
    button.title = originalTitle;
    button.setAttribute('aria-label', originalTitle);
  }, 1400);
}

/**
 * Copies one retrieved passage from the source viewer.
 *
 * @param {HTMLElement} button - Button element receiving the action or feedback.
 * @param {number} index - Zero-based position in the relevant message or source list.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function copySingleSource(button, index) {
  const source = activeRetrievedSources[index];
  if (!source) return;
  await copyTextToClipboard(sourceTextForClipboard(source, index));
  showCopiedFeedback(button);
}

/**
 * Copies all retrieved passages from the active source viewer.
 *
 * @param {HTMLElement} [button] - Button element receiving the action or feedback.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function copyAllRetrievedSources(button = copyAllSourcesButton) {
  if (!activeRetrievedSources.length) return;
  const text = activeRetrievedSources
    .map((source, index) => sourceTextForClipboard(source, index))
    .join('\n\n' + '─'.repeat(60) + '\n\n');
  await copyTextToClipboard(text);
  showCopiedFeedback(button);
}

/**
 * Opens the retrieved-source viewer for an assistant message.
 *
 * @param {Object} message - Chat message record being processed.
 * @returns {void} No value.
 */
function showMessageSources(message) {
  const sources = message?.sources || [];
  if (!sources.length) return;
  activeRetrievedSources = sources;
  activeRetrievedSourceInfo = message?.sourceInfo && typeof message.sourceInfo === 'object'
    ? message.sourceInfo : null;
  if (!activeRetrievedSourceInfo && sources.some(source =>
    Number.isInteger(Number(source?.rerank_rank)) && Number(source.rerank_rank) > 0
  )) {
    activeRetrievedSourceInfo = {reranker_state: 'used'};
  }
  const rerankerStatus = getSourceRerankerStatus(activeRetrievedSourceInfo);
  if (sourcesRerankerStatusElement) {
    sourcesRerankerStatusElement.textContent = rerankerStatus?.label || 'Reranker: status not recorded for this message';
    sourcesRerankerStatusElement.hidden = false;
    sourcesRerankerStatusElement.classList.toggle('is-used', activeRetrievedSourceInfo?.reranker_state === 'used');
    sourcesRerankerStatusElement.classList.toggle('is-not-used', activeRetrievedSourceInfo?.reranker_state !== 'used');
  }
  sourcesContentElement.replaceChildren();
  sources.forEach((source, index) => {
    const card = document.createElement('article');
    card.className = 'source-card';
    const header = document.createElement('div');
    header.className = 'source-card-header';
    const titleWrap = document.createElement('div');
    titleWrap.className = 'source-card-title-wrap';
    const number = document.createElement('span');
    number.className = 'source-card-number';
    number.textContent = `Source ${index + 1}`;
    const title = document.createElement('div');
    title.className = 'source-card-title';
    title.textContent = source.source || source.filename || `Document ${index + 1}`;
    titleWrap.append(number, title);
    const meta = document.createElement('div');
    meta.className = 'source-card-meta';
    const page = source.page_start
      ? (source.page_end && source.page_end !== source.page_start
        ? `Pages ${source.page_start}–${source.page_end}` : `Page ${source.page_start}`)
      : 'Text source';
    const chunkSize = Number.isFinite(Number(source.chunk_size)) && Number(source.chunk_size) > 0
      ? `Chunk size ${Number(source.chunk_size)}` : '';
    const hasRerankScore = source.rerank_score !== null && source.rerank_score !== undefined
      && Number.isFinite(Number(source.rerank_score));
    const embeddingRank = Number.isInteger(Number(source.embedding_rank)) && Number(source.embedding_rank) > 0
      ? `Embedder #${Number(source.embedding_rank)}` : '';
    const queryDetails = Array.isArray(source.query_rank_details)
      ? source.query_rank_details
        .filter(item => Number.isInteger(Number(item?.query_index)))
        .sort((left, right) => Number(left.query_index) - Number(right.query_index))
      : [];
    const legacyQueryRanks = Array.isArray(source.embedding_query_ranks)
      ? source.embedding_query_ranks
        .filter(item => Number.isInteger(Number(item?.query_index)) && Number.isInteger(Number(item?.rank)))
        .sort((left, right) => Number(left.query_index) - Number(right.query_index))
      : [];
    const totalQueryCount = queryDetails.reduce(
      (maximum, item) => Math.max(maximum, Number(item.query_count) || 0), 0
    );
    const showPerQueryDetails = totalQueryCount > 1 || queryDetails.length > 1;
    const queryRankDetails = showPerQueryDetails
      ? queryDetails.map(item => {
        const parts = [];
        if (Number(item.embedding_rank) > 0) parts.push(`Embedder #${Number(item.embedding_rank)}`);
        if (Number(item.rerank_rank) > 0) parts.push(`Reranker #${Number(item.rerank_rank)}`);
        if (item.rerank_score !== null && item.rerank_score !== undefined
            && Number.isFinite(Number(item.rerank_score))) {
          parts.push(`score ${Number(item.rerank_score).toFixed(3)}`);
        }
        const queryLabel = Number(item.query_count) > 1
          ? `Q${item.query_index}/${item.query_count}` : `Q${item.query_index}`;
        return `${queryLabel}: ${parts.join(' · ')}${item.query ? ` — ${item.query}` : ''}`;
      }).join('\n')
      : (legacyQueryRanks.length > 1
        ? `Per-query embedder ranks: ${legacyQueryRanks.map(item => `Q${item.query_index} #${item.rank}`).join(', ')}`
        : '');
    const rerankerRank = Number.isInteger(Number(source.rerank_rank)) && Number(source.rerank_rank) > 0
      ? `Reranker #${Number(source.rerank_rank)}` : '';
    const score = hasRerankScore
      ? `Rerank score ${Number(source.rerank_score).toFixed(3)}`
      : (source.distance !== null && source.distance !== undefined
        && Number.isFinite(Number(source.distance))
        ? `Vector distance ${Number(source.distance).toFixed(3)}` : '');
    const primaryQueryLabel = queryDetails.length === 1 && Number(queryDetails[0].query_count) > 1
      ? `Q${queryDetails[0].query_index}/${queryDetails[0].query_count}` : '';
    const contextGroupRank = Number.isInteger(Number(source.context_group_rank))
      && Number(source.context_group_rank) > 0
      ? `Final group #${Number(source.context_group_rank)}` : '';
    const contextGroupScore = source.context_group_score !== null && source.context_group_score !== undefined
      && Number.isFinite(Number(source.context_group_score))
      ? `Group score ${Number(source.context_group_score).toFixed(3)}` : '';
    meta.textContent = showPerQueryDetails
      ? [page, chunkSize, contextGroupRank, queryDetails.length > 1 ? `${queryDetails.length} query matches` : primaryQueryLabel].filter(Boolean).join(' · ')
      : [page, chunkSize, contextGroupRank, embeddingRank, rerankerRank, score].filter(Boolean).join(' · ');
    const metaTitle = [queryRankDetails, contextGroupScore].filter(Boolean).join('\n');
    if (metaTitle) meta.title = metaTitle;
    const copyButton = document.createElement('button');
    copyButton.type = 'button';
    copyButton.className = 'source-copy-button';
    copyButton.dataset.copySourceIndex = String(index);
    copyButton.title = `Copy Source ${index + 1}`;
    copyButton.setAttribute('aria-label', `Copy Source ${index + 1}`);
    copyButton.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><rect x="9" y="9" width="11" height="11" rx="2"></rect><path d="M15 5V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h1"></path></svg>';
    const right = document.createElement('div');
    right.className = 'source-card-header-right';
    right.append(meta);
    const documentId = String(source.document_id || '').trim();
    const pageNumber = Number(source.page_start);
    const sourceNames = [source.source, source.source_path, source.filename, source.original_pdf_path]
      .map(value => String(value || '').trim())
      .filter(Boolean);
    const sourceName = sourceNames[0] || 'document.pdf';
    const isPdfSource = String(source.source_type || '').trim().toLowerCase() === 'pdf'
      || sourceNames.some(value => value.toLowerCase().endsWith('.pdf'));
    if (documentId && Number.isInteger(pageNumber) && pageNumber > 0 && isPdfSource) {
      const openPdfLink = document.createElement('a');
      openPdfLink.className = 'source-open-pdf-button';
      openPdfLink.href = `/api/knowledge/documents/${encodeURIComponent(documentId)}/open#page=${pageNumber}`;
      openPdfLink.target = '_blank';
      openPdfLink.rel = 'noopener noreferrer';
      openPdfLink.textContent = 'Open PDF';
      openPdfLink.title = `Open ${sourceName} at page ${pageNumber} in a new tab`;
      openPdfLink.setAttribute('aria-label', `Open ${sourceName} at page ${pageNumber} in a new tab`);
      right.appendChild(openPdfLink);
    }
    right.appendChild(copyButton);
    header.append(titleWrap, right);

    const mergedWith = Array.isArray(source.merged_with)
      ? source.merged_with.filter(item => Number.isInteger(Number(item?.source_index))
        && Number(item.source_index) > 0)
      : [];
    if (mergedWith.length) {
      const mergeNote = document.createElement('div');
      mergeNote.className = 'source-card-merge-note';
      const mergeTargets = mergedWith.map(item => {
        const peerIndex = Number(item.source_index);
        const peerChunkSize = Number(item.chunk_size);
        const sizeLabel = Number.isFinite(peerChunkSize) && peerChunkSize > 0
          ? ` (chunk size ${peerChunkSize.toLocaleString()})` : '';
        return `Source ${peerIndex}${sizeLabel}`;
      });
      mergeNote.textContent = `Merged with ${mergeTargets.join(', ')}`;
      mergeNote.title = mergedWith.map(item => {
        const details = [`Source ${Number(item.source_index)}`];
        if (item.chunk_id) details.push(`chunk ID ${item.chunk_id}`);
        if (Number.isFinite(Number(item.chunk_size)) && Number(item.chunk_size) > 0) {
          details.push(`chunk size ${Number(item.chunk_size)}`);
        }
        return details.join(' · ');
      }).join('\n');
      card.append(header, mergeNote);
    } else {
      card.append(header);
    }

    const text = document.createElement('div');
    text.className = 'source-card-text';
    text.textContent = source.text || source.snippet_text || '';
    card.append(text);
    sourcesContentElement.appendChild(card);
  });
  if (copyAllSourcesButton) {
    copyAllSourcesButton.disabled = sources.length === 0;
    copyAllSourcesButton.title = `Copy all ${sources.length} retrieved sources`;
    copyAllSourcesButton.dataset.originalTitle = 'Copy all sources';
  }
  if (!sourcesDialog.open) sourcesDialog.showModal();
}

