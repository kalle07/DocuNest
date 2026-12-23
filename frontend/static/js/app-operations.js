/* @fileoverview Shared operation lifecycle, cancellation, and stale-response coordination. */
(() => {
  'use strict';

  const API_BASE = '/api/operations';
  const activeByScope = new Map();
  const TERMINAL_STATUSES = new Set(['completed', 'cancelled', 'failed']);

  /**
   * Format string or FastAPI/Pydantic validation details without exposing input values.
   *
   * @param {Object} payload - Parsed API error payload.
   * @param {number} status - HTTP response status.
   * @param {string} [fallback] - Fallback message when the payload has no detail.
   * @returns {string} Human-readable error message.
   */
  function formatApiError(payload, status, fallback = '') {
    const detail = payload?.detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (Array.isArray(detail) && detail.length) {
      const issues = detail.map(item => {
        const location = Array.isArray(item?.loc) ? item.loc.join('.') : 'request';
        const message = String(item?.msg || item?.type || 'Invalid value');
        return `${location}: ${message}`;
      });
      return `Request validation failed (${status}): ${issues.join('; ')}`;
    }
    return fallback || `Request failed (${status}).`;
  }

  /**
   * Parse an operation API response and retain useful server validation details.
   *
   * @param {Response} response - Response returned by fetch.
   * @returns {Promise<Object>} Parsed JSON payload.
   * @throws {Error} When the response is not successful or contains invalid JSON.
   */
  async function readJsonResponse(response) {
    let payload;
    let rawBody = '';
    const diagnosticResponse = typeof response.clone === 'function' ? response.clone() : null;
    try {
      payload = await response.json();
    } catch {
      if (diagnosticResponse) {
        try { rawBody = (await diagnosticResponse.text()).trim().slice(0, 4000); } catch { /* use fallback */ }
      }
      const error = new Error(
        `The operation API returned a non-JSON response (${response.status}).`
      );
      error.status = response.status;
      error.diagnosticDetails = rawBody;
      if (typeof appendAppLog === 'function') {
        appendAppLog(
          'API',
          `ERROR: Operation API returned non-JSON HTTP ${response.status}. Raw response excerpt: ${rawBody || '(empty response)'}`,
          true,
        );
      }
      throw error;
    }
    if (!response.ok) {
      throw new Error(formatApiError(payload, response.status, `Operation API request failed (${response.status}).`));
    }
    return payload;
  }

  /**
   * Return whether an operation still owns its UI scope.
   *
   * @param {Object|null} operation - Operation returned by start().
   * @returns {boolean} True only while this is the current, non-aborted operation.
   */
  function isCurrent(operation) {
    return Boolean(
      operation
      && !operation.stale
      && !operation.controller.signal.aborted
      && !operation.cancelRequested
      && activeByScope.get(operation.scope) === operation
    );
  }

  /**
   * Register a new operation with the backend before dispatching its work.
   * A newer operation in the same scope makes prior responses stale, but does
   * not silently cancel the earlier backend operation.
   *
   * @param {string} kind - Stable operation kind such as "chat.generate".
   * @param {Object} [options] - Registration options.
   * @param {string} [options.scope] - Independent UI scope key.
   * @returns {Promise<Object>} Operation handle used by request(), cancel(), and finish().
   */
  async function start(kind, options = {}) {
    const normalizedKind = String(kind || '').trim();
    if (!normalizedKind) throw new TypeError('An operation kind is required.');

    const scope = String(options.scope || normalizedKind).trim();
    const previous = activeByScope.get(scope);
    if (previous) previous.stale = true;

    const operation = {
      id: null,
      kind: normalizedKind,
      scope,
      controller: new AbortController(),
      stale: false,
      cancelRequested: false,
      dispatched: false,
      cancelPromise: null,
      finishPromise: null,
    };
    activeByScope.set(scope, operation);

    try {
      const response = await fetch(API_BASE, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({kind: normalizedKind, scope}),
        cache: 'no-store',
      });
      const result = await readJsonResponse(response);
      operation.id = result.operation_id;
      operation.status = result.status;

      if (!isCurrent(operation)) {
        // The operation is still in 'starting', so the backend can safely
        // mark it cancelled without interrupting an active worker.
        await cancel(operation);
      }
      return operation;
    } catch (error) {
      if (activeByScope.get(scope) === operation) activeByScope.delete(scope);
      throw error;
    }
  }

  /**
   * Mark the registered operation as running and issue one cancellable request.
   *
   * @param {Object} operation - Active operation handle.
   * @param {string} url - Same-origin API URL.
   * @param {Object} [init] - Fetch options, excluding the operation signal/header.
   * @returns {Promise<{response: Response, stale: boolean}>} Response and scope freshness.
   * @throws {DOMException} When the operation has been cancelled.
   */
  async function request(operation, url, init = {}) {
    if (!operation?.id) throw new Error('The operation has not been registered.');
    if (operation.controller.signal.aborted || operation.cancelRequested) {
      throw new DOMException('The operation was cancelled.', 'AbortError');
    }

    if (!operation.dispatched) {
      let runningState;
      try {
        const runningResponse = await fetch(`${API_BASE}/${encodeURIComponent(operation.id)}/running`, {
          method: 'POST',
          cache: 'no-store',
        });
        runningState = await readJsonResponse(runningResponse);
      } catch (error) {
        if (operation.cancelRequested || operation.controller.signal.aborted) {
          throw new DOMException('The operation was cancelled.', 'AbortError');
        }
        throw error;
      }
      operation.status = runningState.status;
      if (
        operation.controller.signal.aborted
        || runningState.status === 'cancelled'
        || runningState.status === 'completed'
        || runningState.status === 'failed'
      ) {
        throw new DOMException('The operation was cancelled before dispatch.', 'AbortError');
      }
      // Once the backend has accepted the running transition, dispatch the
      // worker request even when Stop races with this handshake. The worker
      // must attach the cancellation signal and finalize a cancelling record;
      // otherwise no backend owner exists to complete that transition.
      operation.dispatched = true;
    }

    const headers = new Headers(init.headers || {});
    // All current operation-owned Knowledge requests with a body send JSON.
    // Fetch does not infer application/json from JSON.stringify(), which can
    // make FastAPI treat a valid payload as an untyped body and reject it with
    // HTTP 422 on supported server versions.
    if (init.body !== undefined && init.body !== null && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    headers.set('X-Operation-ID', operation.id);
    const response = await fetch(url, {
      ...init,
      headers,
      signal: operation.controller.signal,
    });

    // FastAPI request-model validation happens before the endpoint is entered.
    // No backend route finally-block can then finalize the already-running
    // operation. Close it here so a 422 cannot orphan the scope and block the
    // next registration/load attempt.
    if (response.status === 422) {
      let message = `Request validation failed (${response.status}).`;
      try {
        const payload = await response.clone().json();
        message = formatApiError(payload, response.status, message);
      } catch {
        // Keep the HTTP status as a useful fallback when the body is not JSON.
      }
      try {
        await finish(operation, 'failed', message);
      } catch {
        // Preserve the original HTTP response; the caller will show its detail.
      }
    }
    return {response, stale: !isCurrent(operation)};
  }

  /**
   * Request server-side cancellation for one operation, then abort its browser request.
   *
   * @param {Object|null} operation - Operation to stop.
   * @param {Object} [options] - Cancellation behavior.
   * @param {boolean} [options.abortRequest=true] - Abort the browser request after signaling the backend.
   * @returns {Promise<Object|null>} Server state or null when no operation was supplied.
   */
  async function cancel(operation, options = {}) {
    if (!operation) return null;
    if (operation.cancelPromise) {
      return operation.cancelPromise.then(result => {
        if (options.abortRequest !== false && operation.cancelRequested) {
          operation.controller.abort();
        }
        return result;
      });
    }

    operation.cancelRequested = true;
    if (!operation.id) {
      operation.controller.abort();
      return {status: 'starting', cancel_requested: true};
    }
    operation.cancelPromise = (async () => {
      let result;
      try {
        const response = await fetch(
          `${API_BASE}/${encodeURIComponent(operation.id)}/cancel`,
          {method: 'POST', cache: 'no-store'},
        );
        result = await readJsonResponse(response);
      } catch (error) {
        // A transport failure does not prove that Stop reached the backend.
        // Keep the original request alive so its worker can settle normally,
        // and allow the user to retry cancellation.
        operation.cancelPromise = null;
        operation.cancelRequested = false;
        throw error;
      }

      operation.status = result.status;
      operation.serverState = result;
      operation.cancelRequested = Boolean(
        result.cancel_requested || result.status === 'cancelling' || result.status === 'cancelled'
      );
      // Do not tear down the browser request when the backend declined Stop
      // because native cleanup has crossed its irreversible boundary.
      if (options.abortRequest !== false && operation.cancelRequested) {
        operation.controller.abort();
      }
      return result;
    })();
    return operation.cancelPromise;
  }

  /**
   * Finalize a registered operation after its work request has settled.
   *
   * @param {Object|null} operation - Operation to finalize.
   * @param {'completed'|'failed'} [outcome] - Result reported by the caller.
   * @param {string} [message] - Optional user-safe status detail.
   * @returns {Promise<Object|null>} Final server state.
   */
  async function finish(operation, outcome = 'completed', message = '') {
    if (!operation?.id) return null;
    if (operation.finishPromise) return operation.finishPromise;

    operation.finishPromise = (async () => {
      try {
        const response = await fetch(
          `${API_BASE}/${encodeURIComponent(operation.id)}/finish`,
          {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({outcome, message: String(message || '').slice(0, 500)}),
            cache: 'no-store',
          },
        );
        const result = await readJsonResponse(response);
        operation.status = result.status;
        operation.serverState = result;
        if (TERMINAL_STATUSES.has(result.status)) {
          if (activeByScope.get(operation.scope) === operation) {
            activeByScope.delete(operation.scope);
          }
        } else {
          // A cancelling operation is still owned by its backend worker. Keep
          // the scope registered until status() observes its terminal state.
          operation.finishPromise = null;
        }
        return result;
      } catch (error) {
        // Keep the operation reachable after a transient acknowledgement failure.
        operation.finishPromise = null;
        throw error;
      }
    })();
    return operation.finishPromise;
  }

  /**
   * Run one task inside the shared operation lifecycle.
   *
   * @param {string} kind - Stable operation kind.
   * @param {string} scope - UI scope whose latest response may update the interface.
   * @param {Function} task - Async callback receiving the operation and request helper.
   * @returns {Promise<Object>} Completion, cancellation, or stale-result descriptor.
   * @throws {Error} Re-throws non-cancellation task failures after finalization.
   */
  async function run(kind, scope, task) {
    const operation = await start(kind, {scope});
    if (!isCurrent(operation)) {
      return {stale: true, operation};
    }

    let outcome = 'completed';
    let message = '';
    try {
      const value = await task({
        operation,
        request: (url, init) => request(operation, url, init),
        isCurrent: () => isCurrent(operation),
      });
      return isCurrent(operation)
        ? {stale: false, value, operation}
        : {stale: true, operation};
    } catch (error) {
      if (operation.cancelRequested || (error?.name === 'AbortError' && operation.controller.signal.aborted)) {
        return {cancelled: true, operation};
      }
      outcome = 'failed';
      message = error?.message || 'Operation failed.';
      throw error;
    } finally {
      await finish(operation, outcome, message);
    }
  }

  /**
   * Bind a Stop control to the active operation in one UI scope.
   *
   * @param {HTMLButtonElement|null} button - Existing Stop button.
   * @param {string} scope - Scope key used when the operation was started.
   * @returns {Function} Listener cleanup function.
   */
  function bindStopButton(button, scope) {
    if (!button) return () => {};
    const listener = async () => {
      const operation = activeByScope.get(scope);
      if (!operation || operation.cancelRequested) return;
      button.disabled = true;
      try {
        await cancel(operation);
      } catch (error) {
        console.error('Could not cancel operation:', error);
      } finally {
        button.disabled = false;
      }
    };
    button.addEventListener('click', listener);
    return () => button.removeEventListener('click', listener);
  }

  /**
   * Retrieve the latest backend state for one operation.
   *
   * @param {Object|string} operation - Operation handle or opaque operation ID.
   * @returns {Promise<Object>} Latest server-side operation state.
   */
  async function status(operation, options = {}) {
    const operationId = typeof operation === 'string' ? operation : operation?.id;
    if (!operationId) throw new Error('An operation ID is required.');
    const query = Number.isFinite(Number(options.after_sequence))
      ? `?after_sequence=${Math.max(0, Number(options.after_sequence))}` : '';
    const response = await fetch(`${API_BASE}/${encodeURIComponent(operationId)}${query}`, {
      cache: 'no-store',
    });
    const result = await readJsonResponse(response);
    if (typeof operation === 'object' && operation) {
      operation.status = result.status;
      operation.serverState = result;
      if (TERMINAL_STATUSES.has(result.status)
          && activeByScope.get(operation.scope) === operation) {
        activeByScope.delete(operation.scope);
      }
    }
    return result;
  }

  /**
   * Read active operations or the bounded operation history from the backend.
   *
   * @param {boolean} [activeOnly] - Exclude terminal records when true.
   * @returns {Promise<Array<Object>>} Operation snapshots.
   */
  async function list(activeOnly = true) {
    const response = await fetch(`${API_BASE}?active_only=${activeOnly ? 'true' : 'false'}`, {
      cache: 'no-store',
    });
    const result = await readJsonResponse(response);
    return result.operations || [];
  }

  window.operationCoordinator = Object.freeze({
    start,
    request,
    cancel,
    finish,
    run,
    isCurrent,
    bindStopButton,
    list,
    status,
    current: scope => activeByScope.get(scope) || null,
  });
})();
