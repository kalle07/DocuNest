/**
 * @fileoverview Markdown conversion, LaTeX normalization, sanitization, syntax highlighting, and MathJax recovery.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

/**
 * Escapes HTML-sensitive characters before text is inserted into markup.
 *
 * @param {string} value - Value to format, display, or store.
 * @returns {string} Result of the operation.
 */
function escapeHtml(value) {
  return value.replace(/[&<>"']/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[character]));
}

/**
 * Extracts the content inside a supported LaTeX delimiter pair.
 *
 * @param {string} source - Source text or source record being processed.
 * @returns {string} Result of the operation.
 */
function mathBody(source) {
  if ((source.startsWith('\\[') && source.endsWith('\\]'))
      || (source.startsWith('$$') && source.endsWith('$$'))) {
    return source.slice(2, -2).trim();
  }
  if (source.startsWith('\\(') && source.endsWith('\\)')) {
    return source.slice(2, -2).trim();
  }
  if (source.startsWith('$') && source.endsWith('$')) {
    return source.slice(1, -1).trim();
  }
  return source;
}

// A fast structural check catches the common malformed-brace errors before MathJax sees them.
// This is deliberately conservative: formulas we cannot balance are shown as source instead.
/**
 * Checks whether a LaTeX expression has balanced opening and closing braces.
 *
 * @param {string} source - Source text or source record being processed.
 * @returns {boolean} Result of the operation.
 */
function hasBalancedMathBraces(source) {
  let depth = 0;
  let backslashRun = 0;
  let inComment = false;

  for (const character of source) {
    if (character === '\n') {
      inComment = false;
      backslashRun = 0;
      continue;
    }
    if (inComment) continue;
    if (character === '\\') {
      backslashRun += 1;
      continue;
    }

    const escaped = backslashRun % 2 === 1;
    backslashRun = 0;
    if (character === '%' && !escaped) {
      inComment = true;
    } else if (!escaped && character === '{') {
      depth += 1;
    } else if (!escaped && character === '}') {
      depth -= 1;
      if (depth < 0) return false;
    }
  }

  return depth === 0;
}

/**
 * Normalizes a LaTeX expression and repairs unambiguous unmatched braces.
 *
 * @param {string} source - Source text or source record being processed.
 * @returns {string} Result of the operation.
 */
function normalizeLatexBody(source) {
  // Repair only unambiguous brace mistakes: discard a closing brace that has
  // no open group, then close any groups still open at the end of the formula.
  // Escaped braces (\\{ and \\}) and braces inside comments are preserved.
  let normalized = '';
  let depth = 0;
  let backslashRun = 0;
  let inComment = false;

  for (const character of source) {
    if (character === '\n') {
      inComment = false;
      backslashRun = 0;
      normalized += character;
      continue;
    }
    if (inComment) {
      normalized += character;
      continue;
    }
    if (character === '\\') {
      backslashRun += 1;
      normalized += character;
      continue;
    }

    const escaped = backslashRun % 2 === 1;
    backslashRun = 0;
    if (character === '%' && !escaped) {
      inComment = true;
      normalized += character;
    } else if (!escaped && character === '{') {
      depth += 1;
      normalized += character;
    } else if (!escaped && character === '}') {
      if (depth > 0) {
        depth -= 1;
        normalized += character;
      }
      // Otherwise this is an unmatched close brace; omit it.
    } else {
      normalized += character;
    }
  }

  if (depth > 0) normalized += '}'.repeat(depth);
  return normalized;
}

const latexTextFunctionNames = new Set([
  'arccos', 'arcsin', 'arctan', 'arg', 'cos', 'cosh', 'cot', 'coth',
  'csc', 'deg', 'det', 'dim', 'exp', 'gcd', 'hom', 'inf', 'ker', 'lg',
  'lim', 'liminf', 'limsup', 'ln', 'log', 'max', 'min', 'Pr', 'sec',
  'sin', 'sinh', 'sup', 'tan', 'tanh'
]);

/**
 * Converts ordinary words in equation text into safe LaTeX text commands.
 *
 * @param {string} source - Source text or source record being processed.
 * @returns {string} Result of the operation.
 */
function normalizeLatexTextWords(source) {
  // Words in a standalone equation (for example Circumference or units) need
  // \text{}; preserve existing text/operator groups before converting words.
  const protectedGroups = [];
  const protectedSource = source.replace(
    /\\(?:text|textrm|textsf|texttt|mathrm|operatorname)\{[^{}]*\}/g,
    match => {
      const token = `\uE000${protectedGroups.length}\uE001`;
      protectedGroups.push({token, source: match});
      return token;
    }
  );
  let normalized = protectedSource.replace(/(?<![\\A-Za-z])([A-Za-z]{2,})(?![A-Za-z])/g, word => {
    return latexTextFunctionNames.has(word) ? word : `\\text{${word}}`;
  });
  for (const group of protectedGroups) normalized = normalized.replaceAll(group.token, group.source);
  return normalized;
}

/**
 * Detects an equation line that is missing explicit math delimiters.
 *
 * @param {string} line - Line passed to this operation.
 * @returns {boolean} Result of the operation.
 */
function looksLikeUndelimitedLatexLine(line) {
  const trimmed = line.trim();
  if (!trimmed || /^(?:[-*+]\s|\d+[.)]\s|#{1,6}\s|>\s)/.test(trimmed)) return false;
  if (/^(?:GGUF_CODE_TOKEN_|GGUF_MATH_TOKEN_)/.test(trimmed)) return false;
  const hasLatexCommand = /\\[A-Za-z]{2,}/.test(trimmed);
  const hasEquationStructure = /(?:=|[+\-*/<>]|\\(?:times|cdot|div|approx|pm|mp|leq|geq|neq|sqrt|sum|int|prod|frac|lim))/.test(trimmed);
  return hasLatexCommand && hasEquationStructure;
}

/**
 * Creates a readable fallback element for a formula that cannot be typeset.
 *
 * @param {Object} source - Source text or source record being processed.
 * @param {boolean} display - Whether the math fallback should use block/display styling.
 * @returns {HTMLElement} Result of the operation.
 */
function mathFallbackElement(source, display) {
  const fallback = document.createElement(display ? 'div' : 'code');
  fallback.className = display ? 'math-fallback math-fallback-display' : 'math-fallback math-fallback-inline';
  fallback.textContent = source;
  fallback.title = 'This formula could not be rendered; showing the original LaTeX.';
  return fallback;
}

// Protect code before extracting math so dollar signs in code are not treated as formulas.
/**
 * Converts Markdown and normalized LaTeX into sanitized HTML.
 *
 * @param {Object} source - Source text or source record being processed.
 * @returns {string} Result of the operation.
 */
function markdownWithMath(source) {
  const codeParts = [];
  const mathParts = [];
  const codePattern = /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`)/g;
  let protectedSource = source.replace(codePattern, match => {
    const token = `GGUF_CODE_TOKEN_${codeParts.length}_END`;
    codeParts.push({token, source: match});
    return token;
  });

  // First protect explicitly delimited math and normalize its body. Then
  // recognize standalone raw LaTeX equation lines (common model output that
  // omitted $...$ / \\( ... \\) delimiters) without touching ordinary prose.
  const mathPattern = /\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$\$[\s\S]*?\$\$|(?<!\\)\$(?!\$)(?:\\.|[^$\n\\])+\$/g;
  protectedSource = protectedSource.replace(mathPattern, match => {
    const display = match.startsWith('\\[') || match.startsWith('$$');
    const token = `GGUF_MATH_TOKEN_${mathParts.length}_END`;
    const body = normalizeLatexBody(normalizeLatexTextWords(mathBody(match)));
    mathParts.push({token, source: match, body, display, balanced: hasBalancedMathBraces(body)});
    return token;
  });

  protectedSource = protectedSource.split('\n').map(line => {
    if (!looksLikeUndelimitedLatexLine(line)) return line;
    const token = `GGUF_MATH_TOKEN_${mathParts.length}_END`;
    const body = normalizeLatexBody(normalizeLatexTextWords(line.trim()));
    mathParts.push({token, source: `\\[${body}\\]`, body, display: true, balanced: hasBalancedMathBraces(body)});
    return token;
  }).join('\n');

  let html = marked.parse(protectedSource);
  for (const item of codeParts) {
    html = html.replaceAll(item.token, marked.parse(item.source));
  }
  for (const item of mathParts) {
    const mathHtml = item.balanced
      ? (item.display
        ? `<div class="math-display" data-math-source="${escapeHtml(item.body)}">${escapeHtml(item.source)}</div>`
        : `<span class="math-inline" data-math-source="${escapeHtml(item.body)}">${escapeHtml(item.source)}</span>`)
      : (item.display
        ? `<div class="math-fallback math-fallback-display">${escapeHtml(item.body)}</div>`
        : `<code class="math-fallback math-fallback-inline">${escapeHtml(item.body)}</code>`);
    const paragraphToken = `<p>${item.token}</p>`;
    html = html.replace(paragraphToken, mathHtml);
    html = html.replaceAll(item.token, mathHtml);
  }
  return DOMPurify.sanitize(html);
}

/**
 * Applies syntax highlighting to code blocks inside a rendered message.
 *
 * @param {HTMLElement} container - DOM container for rendered content.
 * @returns {void} No value.
 */
function highlightCode(container) {
  if (!window.hljs) return;
  container.querySelectorAll('pre code').forEach(block => {
    if (!block.dataset.highlighted) {
      hljs.highlightElement(block);
      block.dataset.highlighted = 'true';
    }
  });
}

/**
 * Restores the original formula when MathJax reports a rendering error.
 *
 * @param {HTMLElement} container - DOM container for rendered content.
 * @returns {*} Result of the operation.
 */
function restoreFailedMath(container) {
  const failedWrappers = container.querySelectorAll(
    '.math-display[data-math-source], .math-inline[data-math-source]'
  );
  let restored = 0;
  failedWrappers.forEach(wrapper => {
    if (!wrapper.querySelector('mjx-merror, [data-mml-node="merror"]')) return;
    const display = wrapper.classList.contains('math-display');
    const fallback = mathFallbackElement(wrapper.dataset.mathSource || '', display);
    wrapper.replaceWith(fallback);
    restored += 1;
  });
  return restored;
}

/**
 * Typesets mathematical expressions inside the supplied message container.
 *
 * @param {HTMLElement} container - DOM container for rendered content.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function typesetMath(container) {
  if (!window.MathJax || !window.MathJax.typesetPromise) return;
  try {
    MathJax.typesetClear([container]);
    await MathJax.typesetPromise([container]);
    restoreFailedMath(container);
  } catch (error) {
    // Keep the response readable if MathJax itself fails; never replace the whole answer with an error.
    console.warn('MathJax typesetting failed; preserving original LaTeX:', error);
    container.querySelectorAll('.math-display[data-math-source], .math-inline[data-math-source]')
      .forEach(wrapper => {
        const display = wrapper.classList.contains('math-display');
        wrapper.replaceWith(mathFallbackElement(wrapper.dataset.mathSource || '', display));
      });
  }
}

let chatFollowOutput = true;
const CHAT_BOTTOM_THRESHOLD_PX = 64;

chatElement.addEventListener('scroll', () => {
  const distanceFromBottom = (
    chatElement.scrollHeight - chatElement.clientHeight - chatElement.scrollTop
  );
  chatFollowOutput = distanceFromBottom <= CHAT_BOTTOM_THRESHOLD_PX;
});

// Track asynchronous layout changes (for example MathJax typesetting or an
// expanded Thinking section) so follow mode still reaches the true end.
if (typeof ResizeObserver === 'function') {
  const chatContentResizeObserver = new ResizeObserver(() => scrollToBottom());
  chatContentResizeObserver.observe(messagesElement);
}

chatScrollBottomButton?.addEventListener('click', () => scrollToBottom(true));

/**
 * Scrolls to the newest message when follow mode is active, or unconditionally
 * when explicitly requested by the persistent jump-to-bottom button.
 *
 * @param {boolean} force - Whether to override the user's current scroll position.
 * @returns {void} No value.
 */
function scrollToBottom(force = false) {
  if (!force && !chatFollowOutput) return;
  if (force) chatFollowOutput = true;
  // An immediate jump keeps follow mode active without scroll-animation events
  // temporarily marking it as inactive while the button moves to the bottom.
  chatElement.scrollTo({
    top: chatElement.scrollHeight,
    behavior: 'auto',
  });
}

/** Re-enable automatic following when a different conversation is restored. */
function resetChatScrollFollow() {
  chatFollowOutput = true;
}

