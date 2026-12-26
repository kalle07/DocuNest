/**
 * @fileoverview GGUF inspection, model setup, VRAM recommendations, model lifecycle, and system-prompt editing.
 *
 * Classic-script feature module. It deliberately shares the global lexical scope with
 * the other frontend scripts to preserve existing cross-feature event wiring.
 * Load order is defined in frontend/index.html; do not reorder these files.
 */
'use strict';

const DEFAULT_KNOWLEDGE_EMBEDDER = 'models/embedder/bge-m3.F16.gguf';
const DEFAULT_KNOWLEDGE_RERANKER = 'models/embedder/bge-reranker-v2-m3-FP16.gguf';
const MODEL_OPERATION_SCOPE = 'model.lifecycle';

openKnowledgeButton?.addEventListener('click', async () => {
  if (!knowledgeDialog.open) knowledgeDialog.showModal();
  try {
    await loadKnowledgeManager();
  } catch (error) {
    runtimeElement.textContent = error.message || String(error);
  }
});
closeKnowledgeButton?.addEventListener('click', () => knowledgeDialog.close());
closeSourcesButton?.addEventListener('click', () => sourcesDialog.close());
copyAllSourcesButton?.addEventListener('click', async () => {
  try {
    await copyAllRetrievedSources(copyAllSourcesButton);
  } catch (error) {
    runtimeElement.textContent = error.message || String(error);
  }
});
sourcesContentElement?.addEventListener('click', async event => {
  const button = event.target.closest('[data-copy-source-index]');
  if (!button) return;
  try {
    await copySingleSource(button, Number(button.dataset.copySourceIndex));
  } catch (error) {
    runtimeElement.textContent = error.message || String(error);
  }
});
knowledgeDialog?.addEventListener('click', event => {
  if (event.target === knowledgeDialog) knowledgeDialog.close();
});
sourcesDialog?.addEventListener('click', event => {
  if (event.target === sourcesDialog) sourcesDialog.close();
});

/**
 * Enables or disables the controls inside a dependent settings group.
 *
 * @param {string} containerId - Container Id passed to this operation.
 * @param {boolean} enabled - Whether the feature or control is enabled.
 * @returns {void} No value.
 */
function setDependentSettingsEnabled(containerId, enabled) {
  const container = document.getElementById(containerId);
  container.classList.toggle('is-disabled', !enabled);
  container.querySelectorAll('input, select').forEach(input => {
    input.disabled = !enabled;
  });
}

/**
 * Synchronizes MoE controls with the current model metadata and selections.
 *
 * @returns {void} No value.
 */
function syncMoeSettings() {
  // The MoE fields are available whenever the selected model is MoE.
  // CPU_MOE is a separate force-all-layers-to-CPU option and must not
  // enable, disable, or zero N_CPU_MOE/cache settings.
  const isMoeModel = Boolean(selectedModelInfo?.is_moe);
  setDependentSettingsEnabled('moe-dependent-settings', isMoeModel);
  cpuMoeToggle.disabled = !isMoeModel;

  const modeNote = document.getElementById('cpu-moe-mode-note');
  if (modeNote) {
    modeNote.textContent = cpuMoeToggle.checked
      ? 'CPU_MOE is ON: force all MoE layers onto the CPU. N_CPU_MOE and cache values remain separate settings.'
      : 'CPU_MOE is OFF: use N_CPU_MOE for partial MoE offloading. The force-all switch is independent of N_CPU_MOE and cache settings.';
  }
}

/**
 * Synchronizes speculative-decoding controls with the current model metadata.
 *
 * @returns {void} No value.
 */
function syncMtpSettings() {
  const enabled = Boolean(mtpToggle.checked);
  setDependentSettingsEnabled('mtp-dependent-settings', enabled);
  const draftMax = document.getElementById('setting-mtp-n-max');
  if (!enabled) {
    draftMax.value = '0';
    document.getElementById('setting-mtp-p-min').value = '0';
  } else if (Number(draftMax.value) < 1) {
    draftMax.value = '3';
  }
}

/**
 * Sets the text content of a model-setup field, using a fallback when needed.
 *
 * @param {string} id - Identifier of the target field or record.
 * @param {string} value - Value to format, display, or store.
 * @param {string} [fallback] - Fallback text used when the requested value is not available.
 * @returns {void} No value.
 */
function setSetupText(id, value, fallback = 'Not reported') {
  document.getElementById(id).textContent = (
    value === null || value === undefined || value === '' ? fallback : String(value)
  );
}

/**
 * Populates the model setup panel from inspected GGUF metadata.
 *
 * @param {Object} modelInfo - Model Info passed to this operation.
 * @param {Object} [options] - Optional configuration values.
 * @returns {void} No value.
 */
function populateModelSetup(modelInfo, {showPanel = true} = {}) {
  selectedModelInfo = modelInfo;
  selectedModelPath = modelInfo.model_path;
  if (showPanel) {
    document.getElementById('advanced-settings-details').open = false;
    setSettingsPanelOpen(true);
  }
  else setSettingsPanelOpen(settingsPanelOpen);

  setSetupText('setup-model-name', modelInfo.model_name, 'Selected GGUF');
  setSetupText('setup-model-size', modelInfo.model_file_size);
  setSetupText('setup-architecture', modelInfo.architecture);
  setSetupText('setup-parameters', modelInfo.parameter_count_label || modelInfo.model_size_label);
  setSetupText(
    'setup-training-context',
    modelInfo.training_context_length
      ? Number(modelInfo.training_context_length).toLocaleString()
      : null
  );
  setSetupText('setup-quantization', modelInfo.quantization);
  const experts = modelInfo.is_moe
    ? `${modelInfo.expert_count ?? '?'} total / ${modelInfo.expert_used_count ?? '?'} active`
    : modelInfo.is_moe === false ? 'Dense / no expert metadata' : 'Unknown';
  setSetupText('setup-experts', experts);
  setSetupText('setup-mtp-info', modelInfo.mtp_detection_status || 'Not reported');

  const layerComposition = modelInfo.recurrent_layers_total !== null
    && modelInfo.recurrent_layers_total !== undefined
    ? `${modelInfo.recurrent_layer_count ?? '?'} recurrent / ${modelInfo.full_attention_layer_count ?? '?'} full attention`
    : modelInfo.block_count !== null && modelInfo.block_count !== undefined
      ? `${modelInfo.block_count} transformer blocks`
      : null;
  setSetupText('setup-layer-composition', layerComposition);

  const ssmFields = modelInfo.ssm_metadata || {};
  const ssmSummary = Object.entries(ssmFields)
    .filter(([key]) => /(?:conv_kernel|state_size|group_count|time_step_rank|inner_size)$/i.test(key))
    .map(([key, value]) => `${key.split('.').pop()}=${value}`)
    .join(', ');
  setSetupText('setup-ssm', modelInfo.is_hybrid ? (ssmSummary || 'Hybrid / recurrent metadata') : (ssmSummary || 'Not detected'));

  const attentionValues = [
    modelInfo.embedding_length ? `emb ${modelInfo.embedding_length}` : null,
    modelInfo.attention_head_count ? `heads ${modelInfo.attention_head_count}` : null,
    modelInfo.attention_head_count_kv ? `KV heads ${modelInfo.attention_head_count_kv}` : null,
    modelInfo.key_length ? `K ${modelInfo.key_length}` : null,
    modelInfo.value_length ? `V ${modelInfo.value_length}` : null
  ].filter(Boolean);
  setSetupText('setup-attention', attentionValues.join(' / ') || null);
  setSetupText(
    'setup-vocabulary',
    modelInfo.vocabulary_size !== null && modelInfo.vocabulary_size !== undefined
      ? Number(modelInfo.vocabulary_size).toLocaleString()
      : null
  );

  const contextWarning = document.getElementById('setup-context-warning');
  const contextLimit = Number(modelInfo.training_context_length);
  contextWarning.hidden = !Number.isInteger(contextLimit) || contextLimit < 256;
  contextWarning.textContent = contextWarning.hidden
    ? ''
    : `GGUF n_ctx_train is the hard maximum context: ${contextLimit.toLocaleString()} tokens. The first load targets 16,384 tokens, capped at n_ctx_train. Larger manual contexts are rejected; lower values reduce KV-cache memory. n_vocab is vocabulary size, not context.`;
  const contextInput = document.getElementById('setting-n-ctx');
  contextInput.max = String(contextLimit);
  document.getElementById('setup-metadata-json').textContent =
    JSON.stringify(modelInfo.metadata_summary || {}, null, 2);

  const firstGuess = modelInfo.file_size_gpu_guess || {};
  const guessText = [
    `GGUF file: ${modelInfo.model_file_size || 'unknown'}`,
    `Initial N_CTX (min(16K, GGUF n_ctx_train)): ${Number(firstGuess.context_tokens).toLocaleString()} tokens`,
    `Estimated KV cache: ${firstGuess.estimated_kv_cache_mib !== null && firstGuess.estimated_kv_cache_mib !== undefined ? `${Number(firstGuess.estimated_kv_cache_mib).toLocaleString()} MiB` : 'metadata incomplete; conservative 1 GiB allowance used'}`,
    `Runtime buffer: ${Number(firstGuess.runtime_buffer_mib ?? 1536).toLocaleString()} MiB`,
    `Estimated total requirement: ${firstGuess.estimated_total_requirement_mib !== undefined ? `${Number(firstGuess.estimated_total_requirement_mib).toLocaleString()} MiB` : 'unknown'}`,
    `Safety reserve: ${Number(firstGuess.safety_margin_mib ?? 512).toLocaleString()} MiB`,
    firstGuess.vram_budget_source === 'live_free_vram'
      ? `Free VRAM at inspection: ${(Number(firstGuess.detected_free_vram_mib) / 1024).toFixed(2)} GiB across ${firstGuess.vram_probe_gpu_count || 'detected'} GPU(s) (${(firstGuess.vram_probe_sources || []).join(' + ')}); estimate budget: ${firstGuess.assumed_vram_gib} GiB`
      : `VRAM fallback budget: ${firstGuess.assumed_vram_gib ?? 16} GiB`,
    `First GPU-layer setting: ${firstGuess.suggested_n_gpu_layers ?? 'unknown'}`,
    ...(modelInfo.is_moe ? [
      `All MoE experts fit estimate: ${firstGuess.all_file_weights_may_fit ? 'yes — keep all experts on GPU' : 'no — partial CPU expert offload suggested'}`,
      'CPU_MOE force-all mode: OFF',
      `First N_CPU_MOE setting: ${firstGuess.suggested_n_cpu_moe ?? 0}${firstGuess.moe_layer_count ? ` / ${firstGuess.moe_layer_count} MoE layers` : ''}`
    ] : []),
    firstGuess.note || 'File-size/context estimate unavailable.'
  ].join('\n');
  document.getElementById('setup-file-size-estimate-text').textContent = guessText;

  const defaults = modelInfo.defaults || {};
  document.getElementById('setting-vram-gib').value = defaults.gpu_vram_gib ?? 16;
  document.getElementById('setting-n-ctx').value = String(defaults.n_ctx);
  document.getElementById('setting-n-gpu-layers').value = defaults.n_gpu_layers ?? -1;
  document.getElementById('setting-type-k').value = defaults.type_k || 'q8_0';
  document.getElementById('setting-type-v').value = defaults.type_v || 'q8_0';
  document.getElementById('setting-kv-unified').checked = defaults.kv_unified !== false;
  document.getElementById('setting-offload-kqv').checked = defaults.offload_kqv !== false;

  const moeNote = document.getElementById('moe-detection-note');
  if (modelInfo.is_moe) {
    let note = `MoE detected: ${modelInfo.expert_count ?? 'unknown'} experts`;
    if (modelInfo.expert_used_count !== null && modelInfo.expert_used_count !== undefined) {
      note += `, ${modelInfo.expert_used_count} active per token`;
    }
    if (modelInfo.moe_layer_count) {
      note += `. ${modelInfo.moe_layer_count} MoE layers detected from ${modelInfo.moe_layer_count_source || 'GGUF metadata'}.`;
    } else {
      note += '. MoE layer count unavailable.';
    }
    const moeFits = Boolean(firstGuess.all_file_weights_may_fit);
    note += moeFits
      ? ` The file-size + ${Number(firstGuess.context_tokens).toLocaleString()}-token context estimate (GGUF maximum n_ctx_train) fits: keep all experts on GPU (N_CPU_MOE=0).`
      : ` The combined estimate exceeds the assumed VRAM: initial N_CPU_MOE=${defaults.n_cpu_moe ?? 0}.`;
    moeNote.textContent = note + ' CPU_MOE remains OFF; measured llama.cpp allocations provide the basis for reload recommendations.';
  } else {
    moeNote.textContent = modelInfo.is_moe === false
      ? 'No MoE expert metadata detected. CPU MoE controls are disabled.'
      : 'MoE status is unknown; no CPU MoE settings are suggested.';
  }
  // CPU_MOE stays OFF. N_CPU_MOE is zero when the combined estimate fits;
  // otherwise metadata-based first-load estimation may suggest partial offload.
  cpuMoeToggle.checked = false;
  cpuMoeToggle.disabled = !modelInfo.is_moe;
  const nCpuMoeInput = document.getElementById('setting-n-cpu-moe');
  nCpuMoeInput.value = String(defaults.n_cpu_moe ?? 0);
  nCpuMoeInput.max = modelInfo.moe_layer_count || 4096;
  document.getElementById('setting-moe-cache-size').value = '0';
  document.getElementById('setting-moe-cache-share').value = '0';
  syncMoeSettings();

  const mtpNote = document.getElementById('mtp-detection-note');
  if (modelInfo.mtp_runtime_status === 'initialization_failed') {
    mtpNote.textContent = `${modelInfo.mtp_detection_status || 'MTP metadata detected'}. Native MTP initialization failed previously for this unchanged GGUF in the current app session. MTP is now OFF by default; you can manually retry it.`;
  } else if (['api_unavailable', 'configuration_unsupported'].includes(modelInfo.mtp_runtime_status)) {
    mtpNote.textContent = `${modelInfo.mtp_detection_status || 'MTP metadata detected'}. ${modelInfo.mtp_runtime_message || 'The current llama-cpp-python build cannot enable speculative MTP.'} MTP is OFF by default; the model can still load normally.`;
  } else if (modelInfo.mtp_runtime_status === 'initialized') {
    mtpNote.textContent = `${modelInfo.mtp_detection_status || 'MTP metadata detected'}. Native MTP initialization succeeded previously in this app session.`;
  } else {
    mtpNote.textContent = modelInfo.mtp_detected
      ? `${modelInfo.mtp_detection_status}. MTP is pre-enabled from GGUF metadata; native runtime support is verified only during model initialization.`
      : modelInfo.mtp_metadata_present
        ? 'MTP-related metadata is present but not enabled. You can override this manually if appropriate.'
        : 'MTP was not detected. Absence of metadata does not prove it is unsupported.';
  }
  mtpToggle.checked = Boolean(defaults.enable_speculative_mtp);
  document.getElementById('setting-mtp-n-max').value = defaults.mtp_draft_n_max ?? (mtpToggle.checked ? 3 : 0);
  document.getElementById('setting-mtp-p-min').value = defaults.mtp_draft_p_min ?? 0;
  syncMtpSettings();

  latestModelLoadReport = null;
  loadAnalysisCard.hidden = true;
  document.getElementById('setup-file-size-estimate').hidden = false;
  loadSelectedModelButton.disabled = false;
  const oldModelLabel = modelReady ? 'Current model remains loaded until LOAD MODEL.' : 'Model not loaded yet.';
  runtimeElement.textContent = `Inspection complete: ${modelInfo.model_name}. ${oldModelLabel}`;
  updateModelActionButtons();
}

/**
 * Formats a memory allocation in MiB and GiB.
 *
 * @param {number} value - Value to format, display, or store.
 * @returns {string} Result of the operation.
 */
function formatMib(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
  const mib = Number(value);
  return `${mib.toLocaleString(undefined, {maximumFractionDigits: 1})} MiB (${(mib / 1024).toFixed(2)} GiB)`;
}

/**
 * Normalizes a model path for case-insensitive comparison.
 *
 * @param {string} value - Value to format, display, or store.
 * @returns {string} Result of the operation.
 */
function normalizeModelPath(value) {
  return String(value || '').replaceAll('/', '\\').toLowerCase();
}

/**
 * Applies runtime settings to panel.
 *
 * @param {Object} settings - Settings object for the operation.
 * @returns {void} No value.
 */
function applyRuntimeSettingsToPanel(settings) {
  if (!settings) return;
  document.getElementById('setting-vram-gib').value = settings.gpu_vram_gib ?? 16;
  document.getElementById('setting-n-ctx').value = settings.n_ctx === undefined || settings.n_ctx === null ? '' : String(settings.n_ctx);
  document.getElementById('setting-n-gpu-layers').value = settings.n_gpu_layers ?? -1;
  document.getElementById('setting-type-k').value = settings.type_k || 'q8_0';
  document.getElementById('setting-type-v').value = settings.type_v || 'q8_0';
  document.getElementById('setting-kv-unified').checked = settings.kv_unified !== false;
  document.getElementById('setting-offload-kqv').checked = settings.offload_kqv !== false;
  cpuMoeToggle.checked = Boolean(settings.cpu_moe);
  document.getElementById('setting-n-cpu-moe').value = settings.n_cpu_moe ?? 0;
  document.getElementById('setting-moe-cache-size').value = settings.moe_cache_size_gib ?? 0;
  document.getElementById('setting-moe-cache-share').value = settings.moe_cache_cpu_share ?? 0;
  mtpToggle.checked = Boolean(settings.enable_speculative_mtp);
  document.getElementById('setting-mtp-n-max').value = settings.mtp_draft_n_max ?? 0;
  document.getElementById('setting-mtp-p-min').value = settings.mtp_draft_p_min ?? 0;
  syncMoeSettings();
  syncMtpSettings();
}

/**
 * Renders measured model allocation and placement information.
 *
 * @param {Object} report - Model load report returned by the backend.
 * @returns {void} No value.
 */
function renderModelLoadReport(report) {
  if (!report) {
    latestModelLoadReport = null;
    loadAnalysisCard.hidden = true;
    document.getElementById('setup-file-size-estimate').hidden = false;
    updateModelActionButtons();
    return;
  }
  if (selectedModelPath && report.model_path
      && normalizeModelPath(selectedModelPath) !== normalizeModelPath(report.model_path)) {
    loadAnalysisCard.hidden = true;
    return;
  }

  latestModelLoadReport = report;
  loadAnalysisCard.hidden = false;
  document.getElementById('setup-file-size-estimate').hidden = true;
  const allocation = report.allocation || {};
  const hardware = report.hardware || {};
  const model = report.model || {};
  const recommendationAvailable = Boolean(report.recommendation_available && report.recommended_settings);
  const headroom = allocation.physical_headroom_mib;

  setSetupText('load-analysis-status', report.load_succeeded === false
    ? `Load attempt failed: ${report.load_error || 'see load log'}`
    : report.recommendation_status === 'max_context_estimate'
      ? 'All model layers fit on the GPU. The suggested context remains within the GGUF n_ctx_train maximum.'
      : ['conservative_moe_estimate', 'conservative_moe_optimization'].includes(report.recommendation_status)
        ? 'Actual llama.cpp allocations captured; suggested next-load MoE settings are a conservative estimate, not a measured optimum.'
        : report.recommendation_status === 'needs_more_measurements'
          ? 'Runtime measurement captured; a recommendation cannot yet be calculated safely.'
          : 'Actual llama.cpp allocation measurements captured.');
  setSetupText('load-gpu-name', hardware.gpu_name);
  setSetupText('load-vram-total', hardware.total_vram_mib !== null && hardware.total_vram_mib !== undefined
    ? `${formatMib(hardware.total_vram_mib)}${hardware.vram_is_assumed ? ' (assumed)' : ''}`
    : null);
  setSetupText('load-gpu-weights', formatMib(allocation.gpu_model_mib));
  setSetupText('load-host-experts', formatMib(allocation.host_experts_mib));
  setSetupText('load-cpu-mapped', formatMib(allocation.cpu_mapped_model_mib));
  setSetupText('load-model-buffers-total', formatMib(allocation.model_weight_buffers_total_mib));
  setSetupText('load-moe-cache', formatMib(allocation.moe_cache_mib));
  setSetupText('load-kv-cache', formatMib(allocation.kv_cache_at_fixed_context_mib ?? allocation.kv_cache_mib));
  const kvAllocations = Array.isArray(allocation.kv_cache_allocations)
    ? allocation.kv_cache_allocations
    : [];
  const uniqueKvTypes = (key) => [...new Set(kvAllocations.map((item) => item[key]).filter(Boolean))];
  const kTypes = uniqueKvTypes('type_k');
  const vTypes = uniqueKvTypes('type_v');
  setSetupText('load-kv-types', kvAllocations.length
    ? `K ${kTypes.join(' + ') || '?'} / V ${vTypes.join(' + ') || '?'}; `
      + `${formatMib(allocation.kv_cache_k_mib)} / ${formatMib(allocation.kv_cache_v_mib)} `
      + `(${kvAllocations.length} cache allocations)`
    : null);
  setSetupText('load-other-buffers', formatMib(allocation.other_gpu_buffers_mib));
  setSetupText('load-gpu-required', formatMib(allocation.required_gpu_mib));
  setSetupText('load-gpu-headroom', headroom === null || headroom === undefined
    ? null
    : `${headroom >= 0 ? '+' : ''}${Number(headroom).toLocaleString(undefined, {maximumFractionDigits: 1})} MiB`);
  setSetupText('load-context', allocation.measured_context
    ? `${Number(allocation.measured_context).toLocaleString()} / ${Number(allocation.configured_context || 0).toLocaleString()}`
    : allocation.configured_context ? `— / ${Number(allocation.configured_context).toLocaleString()}` : null);
  setSetupText('load-layers', allocation.physical_layers_total
    ? `${allocation.physical_layers_loaded ?? '?'} / ${allocation.physical_layers_total} physical; ${allocation.repeating_layers_loaded ?? '?'} repeating on GPU`
    : allocation.repeating_layers_loaded !== null && allocation.repeating_layers_loaded !== undefined
      ? `${allocation.repeating_layers_loaded} repeating on GPU`
      : null);

  const reason = report.recommendation_reason || 'No complete recommendation is available from this load.';
  const isRoughEstimate = report.recommendation_status === 'conservative_moe_estimate'
    || report.recommendation_status === 'conservative_moe_optimization'
    || report.recommendation_status === 'max_context_estimate';
  document.getElementById('load-recommendation-reason').textContent = recommendationAvailable
    ? `${isRoughEstimate ? 'Conservative estimate (not a measured optimum)' : 'Measured recommendation'}: ${reason}`
    : `No automatic settings to apply: ${reason}`;

  const recommendedValues = document.getElementById('load-recommended-values');
  const suggested = report.recommended_settings;
  if (recommendationAvailable && suggested) {
    const recommendationDetails = report.recommendation_details || {};
    const feedback = report.optimization_feedback || {};
    const contextLabel = report.recommendation_status === 'max_context_estimate'
      ? ' (estimated VRAM-safe value within n_ctx_train)'
      : report.recommendation_status === 'reduce_context'
          ? ' (reduced within GGUF n_ctx_train for VRAM headroom)'
          : ' (unchanged)';
    const suggestedLines = [
      `Available VRAM: ${suggested.gpu_vram_gib ?? 'unchanged'} GiB`,
      `N_CTX: ${suggested.n_ctx ?? 'unchanged'}${contextLabel}`,
      `N_GPU_LAYERS: ${suggested.n_gpu_layers ?? 'unchanged'}`,
      `TYPE_K / TYPE_V: ${suggested.type_k ?? '?'} / ${suggested.type_v ?? '?'}`,
      `KV_UNIFIED: ${Boolean(suggested.kv_unified)}`,
      `CPU_MOE (force all MoE layers to CPU): ${Boolean(suggested.cpu_moe)}`,
      `N_CPU_MOE (partial offload count): ${suggested.n_cpu_moe ?? 0}`,
      `MOE_CACHE_SIZE: ${suggested.moe_cache_size_gib ?? 0} GiB`,
      `MOE_CACHE_CPU_SHARE: ${suggested.moe_cache_cpu_share ?? 0}`,
      `MTP: ${Boolean(suggested.enable_speculative_mtp)}`,
      `MTP_DRAFT_N_MAX: ${suggested.mtp_draft_n_max ?? 0}`,
      `MTP_DRAFT_P_MIN: ${suggested.mtp_draft_p_min ?? 0}`
    ];
    if (feedback.next_load_number) {
      const completedLoads = Number(feedback.successful_runtime_loads || 0);
      suggestedLines.push(
        `Optimization pass: next load #${Number(feedback.next_load_number)}; `
        + `${completedLoads} successful runtime load(s) recorded in this model profile`
      );
    }
    const kvValidation = report.kv_cache_setting_validation || {};
    if (kvValidation.type_k_matches === false || kvValidation.type_v_matches === false) {
      suggestedLines.push(
        `Runtime cache type differs from request: K ${kvValidation.requested_type_k} → ${(kvValidation.actual_type_k || []).join(' / ') || '?'}, `
        + `V ${kvValidation.requested_type_v} → ${(kvValidation.actual_type_v || []).join(' / ') || '?'}`
      );
    } else if (kvValidation.has_mixed_cache_types) {
      suggestedLines.push('Multiple actual K/V cache types were detected; no single global type can represent every cache allocation.');
    }
    if (['max_context_estimate', 'reduce_context'].includes(report.recommendation_status)) {
      const details = recommendationDetails;
      suggestedLines.push(
        `GGUF maximum context (n_ctx_train): ${details.training_context_limit ? Number(details.training_context_limit).toLocaleString() : Number(selectedModelInfo?.training_context_length || 0).toLocaleString()}`,
        `Measured allocated context (llama_context: n_ctx_seq): ${details.current_context ? Number(details.current_context).toLocaleString() : 'unknown'}`,
        `Measured KV growth: ${details.measured_kv_mib_per_token ?? '?'} MiB/token`,
        `Estimated remaining headroom after safety margin: ${details.estimated_remaining_headroom_after_vram_margin_mib ?? '?'} MiB`
      );
    }
    recommendedValues.value = suggestedLines.join('\n');
  } else {
    recommendedValues.value = reason;
  }
  applySuggestedValuesButton.disabled = !recommendationAvailable || isGenerating || modelActionPending;
  updateModelActionButtons();
}

/**
 * Applies the displayed model-load recommendations to the setup fields.
 *
 * @returns {void} No value.
 */
function applyRecommendedSettings() {
  const recommendation = latestModelLoadReport?.recommended_settings;
  if (!recommendation) return;
  const setRecommendedValue = (id, key, transform = String) => {
    if (!Object.prototype.hasOwnProperty.call(recommendation, key)
        || recommendation[key] === null || recommendation[key] === undefined) return;
    document.getElementById(id).value = transform(recommendation[key]);
  };
  const setRecommendedChecked = (element, key) => {
    if (Object.prototype.hasOwnProperty.call(recommendation, key)
        && typeof recommendation[key] === 'boolean') {
      element.checked = recommendation[key];
    }
  };

  // Suggestions only prefill fields the optimizer actually calculated.
  // Missing values leave the user's current manual selections untouched.
  setRecommendedValue('setting-vram-gib', 'gpu_vram_gib');
  setRecommendedValue('setting-n-ctx', 'n_ctx');
  setRecommendedValue('setting-n-gpu-layers', 'n_gpu_layers');
  setRecommendedValue('setting-type-k', 'type_k');
  setRecommendedValue('setting-type-v', 'type_v');
  setRecommendedChecked(document.getElementById('setting-kv-unified'), 'kv_unified');
  setRecommendedChecked(document.getElementById('setting-offload-kqv'), 'offload_kqv');
  if (selectedModelInfo?.is_moe) setRecommendedChecked(cpuMoeToggle, 'cpu_moe');
  setRecommendedValue('setting-n-cpu-moe', 'n_cpu_moe');
  setRecommendedValue('setting-moe-cache-size', 'moe_cache_size_gib');
  setRecommendedValue('setting-moe-cache-share', 'moe_cache_cpu_share');
  setRecommendedChecked(mtpToggle, 'enable_speculative_mtp');
  setRecommendedValue('setting-mtp-n-max', 'mtp_draft_n_max');
  setRecommendedValue('setting-mtp-p-min', 'mtp_draft_p_min');
  syncMoeSettings();
  syncMtpSettings();
  const recommendationStatus = latestModelLoadReport?.recommendation_status;
  const optimizedMoe = recommendationStatus === 'conservative_moe_optimization';
  const contextEstimate = ['max_context_estimate', 'reduce_context'].includes(recommendationStatus);
  const nextLoadNumber = Number(latestModelLoadReport?.optimization_feedback?.next_load_number || 0);
  const nextLoadLabel = nextLoadNumber ? `Load #${nextLoadNumber} suggestion` : 'Suggestion';
  runtimeElement.textContent = optimizedMoe
    ? `${nextLoadLabel} for MoE copied to editable fields. You can change any value; nothing loads until you press RELOAD MODEL.`
    : contextEstimate
      ? `${nextLoadLabel} for context copied to editable fields. You can change any value; nothing loads until you press RELOAD MODEL.`
      : `${nextLoadLabel} copied to editable setup fields. You can change any value; nothing loads until you press RELOAD MODEL.`;
}

/**
 * Reads and validates a numeric setting from the model setup panel.
 *
 * @param {string} id - Identifier of the target field or record.
 * @param {string} label - Human-readable field label.
 * @param {Object} [options] - Optional configuration values.
 * @returns {number} Result of the operation.
 * @throws {Error} If the operation cannot complete.
 */
function readNumber(id, label, {integer = false, min = null, max = null} = {}) {
  const input = document.getElementById(id);
  const value = Number(input.value);
  if (!Number.isFinite(value) || (integer && !Number.isInteger(value))) {
    throw new Error(`${label} must be ${integer ? 'an integer' : 'a number'}.`);
  }
  if (min !== null && value < min) throw new Error(`${label} must be at least ${min}.`);
  if (max !== null && value > max) throw new Error(`${label} must not exceed ${max}.`);
  return value;
}

/**
 * Reads and validates the model settings currently displayed in the GUI.
 *
 * @returns {Object} Result of the operation.
 */
function collectModelSettings() {
  const isMoeModel = Boolean(selectedModelInfo?.is_moe);
  const cpuMoe = Boolean(cpuMoeToggle.checked && isMoeModel);
  const useMtp = Boolean(mtpToggle.checked);
  return {
    gpu_vram_gib: readNumber('setting-vram-gib', 'Available VRAM', {min: 0.01, max: 128}),
    n_ctx: readNumber('setting-n-ctx', 'Context size', {integer: true, min: 256, max: Number(selectedModelInfo?.training_context_length)}),
    n_gpu_layers: readNumber('setting-n-gpu-layers', 'GPU layers', {integer: true, min: -1, max: 4096}),
    type_k: document.getElementById('setting-type-k').value,
    type_v: document.getElementById('setting-type-v').value,
    kv_unified: document.getElementById('setting-kv-unified').checked,
    offload_kqv: document.getElementById('setting-offload-kqv').checked,
    cpu_moe: cpuMoe,
    n_cpu_moe: isMoeModel ? readNumber('setting-n-cpu-moe', 'N_CPU_MOE', {integer: true, min: 0, max: selectedModelInfo?.moe_layer_count || selectedModelInfo?.block_count || 4096}) : 0,
    moe_cache_size_gib: isMoeModel ? readNumber('setting-moe-cache-size', 'MoE cache size', {min: 0, max: 128}) : 0,
    moe_cache_cpu_share: isMoeModel ? readNumber('setting-moe-cache-share', 'MoE cache CPU share', {min: 0, max: 1}) : 0,
    enable_speculative_mtp: useMtp,
    mtp_draft_n_max: useMtp ? readNumber('setting-mtp-n-max', 'MTP draft tokens', {integer: true, min: 1, max: 32}) : 0,
    mtp_draft_p_min: useMtp ? readNumber('setting-mtp-p-min', 'MTP draft probability', {min: 0, max: 1}) : 0
  };
}

/**
 * Synchronizes the shared chat Stop control with model lifecycle work.
 *
 * @param {Object|null} [serverState] - Latest backend operation snapshot.
 * @returns {void} No value.
 */
function updateModelOperationStopControl(serverState = null) {
  const operation = window.operationCoordinator?.current(MODEL_OPERATION_SCOPE);
  if (!operation || isGenerating) return;
  stopButton.hidden = false;
  stopButton.disabled = Boolean(
    operation.cancelRequested || serverState?.cancellable === false
  );
  stopButton.title = serverState?.cancellable === false
    ? 'Native model cleanup has started and cannot be interrupted safely.'
    : 'Stop the current GGUF inspection, model load, replacement, or unload.';
  stopButton.setAttribute('aria-label', 'Stop model operation');
}

/**
 * Polls the backend-owned operation until its worker reaches a terminal state.
 *
 * @param {Object} operation - Registered model operation.
 * @returns {Promise<Object>} Final backend operation snapshot.
 */
async function waitForModelOperation(operation, {stopAtLoadDispatch = false} = {}) {
  while (true) {
    try {
      const state = await window.operationCoordinator.status(operation);
      updateModelOperationStopControl(state);
      if (['completed', 'cancelled', 'failed'].includes(state.status)) return state;
      if (stopAtLoadDispatch && state.phase === 'awaiting_load_dispatch') return state;
      if (state.message) runtimeElement.textContent = state.message;
    } catch (error) {
      // A transient status-request failure must never cause the browser to
      // finish an operation that is still owned by a native model worker.
      runtimeElement.textContent = 'Waiting for the model worker status…';
    }
    await new Promise(resolve => window.setTimeout(resolve, 500));
  }
}

/**
 * Determines whether the backend has accepted this request as active work.
 *
 * @param {Object} operation - Registered model lifecycle operation.
 * @returns {Promise<boolean>} True when a backend request/worker may still own it.
 */
async function modelBackendOwnsWork(operation) {
  if (!operation?.dispatched) return false;
  try {
    const state = await window.operationCoordinator.status(operation);
    if (['completed', 'cancelled', 'failed'].includes(state.status)) return false;
    return !['starting', 'running', 'awaiting_load_dispatch'].includes(state.phase);
  } catch (error) {
    // A lost status response is not proof that the native worker has stopped.
    // Keep ownership and retry through waitForModelOperation instead.
    return true;
  }
}

/**
 * Waits for accepted backend work after a request/response transport failure.
 *
 * @param {Object} operation - Registered model lifecycle operation.
 * @param {string} fallbackMessage - Safe message used when the worker has no detail.
 * @returns {Promise<Object>} Final backend operation state.
 */
async function settleAcceptedModelWork(
  operation,
  fallbackMessage,
  {stopAtLoadDispatch = false} = {}
) {
  const finalState = await waitForModelOperation(operation, {stopAtLoadDispatch});
  runtimeElement.textContent = finalState.message || fallbackMessage;
  return finalState;
}

/**
 * Finishes the browser-owned side of a model operation and restores its controls.
 *
 * @param {Object|null} operation - Registered operation, if one was created.
 * @param {'completed'|'failed'} [outcome] - Browser-side outcome.
 * @param {string} [message] - Failure or completion message.
 * @returns {Promise<void>} Resolves after server acknowledgement.
 */
async function finalizeModelOperation(operation, outcome = 'completed', message = '') {
  if (!operation) return;
  try {
    await window.operationCoordinator.finish(operation, outcome, message);
  } finally {
    stopButton.hidden = isGenerating;
    stopButton.disabled = false;
    stopButton.setAttribute('aria-label', 'Stop generation');
    stopButton.title = 'Stop generation';
  }
}

/**
 * Starts a shared model lifecycle operation and exposes the Stop control.
 *
 * @param {string} kind - Stable backend operation kind.
 * @returns {Promise<Object>} Registered operation handle.
 */
async function startModelOperation(kind) {
  const operation = await window.operationCoordinator.start(kind, {
    scope: MODEL_OPERATION_SCOPE,
  });
  updateModelOperationStopControl();
  runtimeElement.textContent = 'Starting model operation…';
  return operation;
}

/**
 * Dispatches the model load request for an already registered operation.
 *
 * @param {Object} operation - Registered model operation.
 * @returns {Promise<Object>} API response payload.
 */
async function dispatchModelLoad(operation, onWorkerAccepted = () => {}) {
  const settings = collectModelSettings();
  const {response} = await window.operationCoordinator.request(
    operation,
    '/api/model/load',
    {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model_path: selectedModelPath, settings}),
    },
  );
  if (!response.ok) await readApiJson(response, 'Could not start model loading.');
  // HTTP 2xx means the backend has accepted this operation and either started
  // its background worker or confirmed the already-unloaded terminal state.
  onWorkerAccepted();
  const result = await readApiJson(response, 'Could not start model loading.');
  if (result.effective_settings) applyEffectiveModelSettings(result.effective_settings);
  setModelStatus(result.load_status);
  runtimeElement.textContent = result.message || `Loading ${selectedModelInfo.model_name}…`;
  return result;
}

/**
 * Opens and inspects a GGUF model, then immediately loads it with suggested settings.
 *
 * @returns {Promise<void>} Resolves when the operation completes or is cancelled.
 * @throws {Error} If the operation cannot complete.
 */
async function openModel() {
  if (isGenerating || modelActionPending) return;

  modelActionPending = true;
  updateModelActionButtons();
  runtimeElement.textContent = 'Choose a GGUF file to inspect…';
  let operation = null;
  let backgroundLoadStarted = false;
  let outcome = 'completed';
  let failureMessage = '';

  try {
    // The native OS file picker is modal and cannot be dismissed by an HTTP
    // cancellation request. The user can close it with Escape; tracking starts
    // immediately after a file has been selected.
    const browseResponse = await fetch('/api/model/browse', {method: 'POST'});
    const selection = await browseResponse.json();
    if (!browseResponse.ok) {
      throw new Error(selection.detail || 'Could not open the GGUF file dialog.');
    }
    if (selection.cancelled) {
      runtimeElement.textContent = 'Model selection cancelled.';
      return;
    }

    operation = await startModelOperation('model.open_and_load');
    selectedModelPath = null;
    selectedModelInfo = null;
    loadSelectedModelButton.disabled = true;
    setSettingsPanelOpen(false);
    statusElement.textContent = selection.model_name || 'Selected GGUF';
    runtimeElement.textContent = `Reading GGUF metadata for ${selection.model_name}…`;

    const {response: analyzeResponse} = await window.operationCoordinator.request(
      operation,
      '/api/model/analyze',
      {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({model_path: selection.model_path}),
      },
    );
    const analysis = await analyzeResponse.json();
    if (!analyzeResponse.ok) throw new Error(analysis.detail || 'Could not inspect the selected GGUF.');
    if (operation.cancelRequested || !window.operationCoordinator.isCurrent(operation)) {
      throw new DOMException('GGUF inspection was cancelled.', 'AbortError');
    }

    // Metadata inspection produces the first-load settings. Keep the same
    // operation ID through load/replacement so Stop owns the entire workflow.
    populateModelSetup(analysis.model_info);
    await dispatchModelLoad(operation, () => { backgroundLoadStarted = true; });
    const finalState = await waitForModelOperation(operation);
    if (finalState.status === 'cancelled') {
      runtimeElement.textContent = finalState.message || 'Model loading cancelled safely.';
    } else if (finalState.status === 'failed') {
      throw new Error(finalState.message || 'Model loading failed.');
    } else {
      runtimeElement.textContent = finalState.message || 'Model loaded successfully.';
    }
  } catch (error) {
    const backendOwnsWork = backgroundLoadStarted
      || (operation && await modelBackendOwnsWork(operation));
    if (backendOwnsWork) {
      try {
        const finalState = await settleAcceptedModelWork(
          operation,
          'The model operation finished; refresh status to verify the active model.',
          {stopAtLoadDispatch: true}
        );
        if (finalState.phase === 'awaiting_load_dispatch' && !finalState.cancel_requested) {
          outcome = 'failed';
          failureMessage = 'GGUF inspection finished, but its response was lost before model loading could start. Open the GGUF again.';
          runtimeElement.textContent = failureMessage;
        } else if (finalState.status === 'failed') {
          outcome = 'failed';
          failureMessage = finalState.message || error.message || 'Model loading failed.';
        }
      } catch (waitError) {
        runtimeElement.textContent = waitError.message || String(waitError);
      }
    } else if (operation?.cancelRequested || error?.name === 'AbortError') {
      runtimeElement.textContent = backgroundLoadStarted
        ? 'Model loading cancelled safely.'
        : 'GGUF inspection cancelled.';
    } else {
      outcome = 'failed';
      failureMessage = error.message || String(error);
      runtimeElement.textContent = failureMessage;
    }
    markSelectedModelMtpInitializationFailed(failureMessage || error.message || String(error));
  } finally {
    if (operation) {
      try {
        await finalizeModelOperation(operation, outcome, failureMessage);
      } catch (error) {
        console.error('Could not finalize GGUF operation:', error);
      }
    }
    modelActionPending = false;
    updateModelActionButtons();
  }
}

/**
 * Remember a failed native MTP initialization in the currently selected model UI.
 * The backend stores the same result for subsequent inspections in this session.
 * @param {string} message - Full load failure message.
 * @returns {void}
 */
function markSelectedModelMtpInitializationFailed(message) {
  const detail = String(message || '');
  if (!detail.includes('Speculative MTP initialization failed.')) return;

  if (selectedModelInfo) {
    selectedModelInfo.mtp_runtime_status = 'initialization_failed';
    selectedModelInfo.mtp_runtime_message = detail;
    if (!selectedModelInfo.defaults) selectedModelInfo.defaults = {};
    selectedModelInfo.defaults.enable_speculative_mtp = false;
    selectedModelInfo.defaults.mtp_draft_n_max = 0;
  }
  mtpToggle.checked = false;
  document.getElementById('setting-mtp-n-max').value = '0';
  syncMtpSettings();
  const note = document.getElementById('mtp-detection-note');
  if (note) {
    note.textContent = 'GGUF MTP metadata was detected, but native MTP initialization failed. MTP has been turned OFF for the next load of this file; you can manually re-enable it to retry.';
  }
}

/**
 * Reflects the MTP result of a successful native model load in the setup panel.
 * @param {Object|null} modelInfo - Metadata for the currently loaded GGUF.
 * @returns {void}
 */
function syncLoadedMtpRuntimeStatus(modelInfo) {
  if (!modelInfo || !selectedModelInfo) return;
  if (selectedModelPath && modelInfo.model_path
      && normalizeModelPath(selectedModelPath) !== normalizeModelPath(modelInfo.model_path)) return;
  const runtimeStatus = modelInfo.mtp_runtime_status;
  if (!['initialized', 'api_unavailable', 'configuration_unsupported'].includes(runtimeStatus)) return;
  if (selectedModelInfo.mtp_runtime_status === runtimeStatus) return;

  selectedModelInfo.mtp_runtime_status = runtimeStatus;
  selectedModelInfo.mtp_runtime_message = modelInfo.mtp_runtime_message || null;
  const note = document.getElementById('mtp-detection-note');
  if (runtimeStatus === 'initialized') {
    if (note) note.textContent = `${selectedModelInfo.mtp_detection_status || 'MTP metadata detected'}. Native MTP initialization succeeded for this model in the current app session.`;
    return;
  }

  mtpToggle.checked = false;
  document.getElementById('setting-mtp-n-max').value = '0';
  syncMtpSettings();
  if (selectedModelInfo.defaults) {
    selectedModelInfo.defaults.enable_speculative_mtp = false;
    selectedModelInfo.defaults.mtp_draft_n_max = 0;
  }
  if (note) {
    note.textContent = `${selectedModelInfo.mtp_detection_status || 'MTP metadata detected'}. ${modelInfo.mtp_runtime_message || 'The current llama-cpp-python build could not enable speculative MTP.'} MTP is OFF by default for this unchanged GGUF in the current app session; you can manually override it.`;
  }
}

/**
 * Applies the effective runtime settings returned by the backend.
 *
 * @param {Object} settings - Settings object for the operation.
 * @returns {void} No value.
 */
function applyEffectiveModelSettings(settings) {
  if (!settings || typeof settings !== 'object') return;
  const values = {
    'setting-vram-gib': settings.gpu_vram_gib,
    'setting-n-ctx': settings.n_ctx,
    'setting-n-gpu-layers': settings.n_gpu_layers,
    'setting-type-k': settings.type_k,
    'setting-type-v': settings.type_v,
    'setting-n-cpu-moe': settings.n_cpu_moe,
    'setting-moe-cache-size': settings.moe_cache_size_gib,
    'setting-moe-cache-share': settings.moe_cache_cpu_share,
    'setting-mtp-n-max': settings.mtp_draft_n_max,
    'setting-mtp-p-min': settings.mtp_draft_p_min
  };
  Object.entries(values).forEach(([id, value]) => {
    const input = document.getElementById(id);
    if (input && value !== undefined && value !== null) input.value = String(value);
  });
  if (settings.kv_unified !== undefined) document.getElementById('setting-kv-unified').checked = Boolean(settings.kv_unified);
  if (settings.offload_kqv !== undefined) document.getElementById('setting-offload-kqv').checked = Boolean(settings.offload_kqv);
  if (settings.cpu_moe !== undefined) cpuMoeToggle.checked = Boolean(settings.cpu_moe);
  if (settings.enable_speculative_mtp !== undefined) mtpToggle.checked = Boolean(settings.enable_speculative_mtp);
  syncMoeSettings();
  syncMtpSettings();
}

/**
 * Loads the inspected GGUF using the currently selected model settings.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function loadSelectedModel() {
  if (!selectedModelPath || !selectedModelInfo || isGenerating || modelActionPending) return;

  try {
    collectModelSettings();
  } catch (error) {
    runtimeElement.textContent = error.message || String(error);
    return;
  }

  modelActionPending = true;
  loadSelectedModelButton.disabled = true;
  updateModelActionButtons();
  runtimeElement.textContent = `Starting model load: ${selectedModelInfo.model_name}…`;
  let operation = null;
  let outcome = 'completed';
  let failureMessage = '';
  let backgroundLoadStarted = false;

  try {
    operation = await startModelOperation('model.load');
    await dispatchModelLoad(operation, () => { backgroundLoadStarted = true; });
    const finalState = await waitForModelOperation(operation);
    if (finalState.status === 'cancelled') {
      runtimeElement.textContent = finalState.message || 'Model loading cancelled safely.';
    } else if (finalState.status === 'failed') {
      throw new Error(finalState.message || 'Model loading failed.');
    } else {
      runtimeElement.textContent = finalState.message || 'Model loaded successfully.';
    }
  } catch (error) {
    const backendOwnsWork = backgroundLoadStarted
      || (operation && await modelBackendOwnsWork(operation));
    if (backendOwnsWork) {
      try {
        const finalState = await settleAcceptedModelWork(
          operation,
          'The model operation finished; refresh status to verify the active model.'
        );
        if (finalState.status === 'failed') {
          outcome = 'failed';
          failureMessage = finalState.message || error.message || 'Model loading failed.';
          loadSelectedModelButton.disabled = false;
        }
      } catch (waitError) {
        runtimeElement.textContent = waitError.message || String(waitError);
      }
    } else if (operation?.cancelRequested || error?.name === 'AbortError') {
      runtimeElement.textContent = 'Model load cancelled before native initialization.';
    } else {
      outcome = 'failed';
      failureMessage = error.message || String(error);
      runtimeElement.textContent = failureMessage;
      loadSelectedModelButton.disabled = false;
    }
    markSelectedModelMtpInitializationFailed(failureMessage || error.message || String(error));
  } finally {
    if (operation) {
      try {
        await finalizeModelOperation(operation, outcome, failureMessage);
      } catch (error) {
        console.error('Could not finalize model load operation:', error);
      }
    }
    modelActionPending = false;
    updateModelActionButtons();
  }
}

/**
 * Cancels the current GGUF selection or inspection workflow.
 *
 * @returns {void} No value.
 */
function cancelModelSelection() {
  if (modelActionPending || modelLoadStatus === 'loading' || modelLoadStatus === 'unloading') return;
  selectedModelPath = null;
  selectedModelInfo = null;
  setSettingsPanelOpen(false);
  loadSelectedModelButton.disabled = true;
  runtimeElement.textContent = modelReady
    ? 'Current model remains loaded.'
    : 'Select a GGUF model using Open GGUF in the upper-left controls.';
  updateModelActionButtons();
}


/**
 * Unloads the active language model while preserving application data.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function unloadModel() {
  if (isGenerating || modelActionPending) return;
  if (!window.confirm(
    'Unload the model? Your conversation history will be kept. '
    + 'After loading again, the next request will include the full conversation.'
  )) return;

  modelActionPending = true;
  updateModelActionButtons();
  runtimeElement.textContent = 'Starting model unload…';
  let operation = null;
  let outcome = 'completed';
  let failureMessage = '';
  let backgroundUnloadStarted = false;

  try {
    operation = await startModelOperation('model.unload');
    const {response} = await window.operationCoordinator.request(
      operation,
      '/api/model/unload',
      {method: 'POST'},
    );
    if (!response.ok) await readApiJson(response, 'Could not unload model.');
    backgroundUnloadStarted = true;
    const result = await readApiJson(response, 'Could not unload model.');
    setModelStatus(result.load_status);
    runtimeElement.textContent = result.message || 'Model unload requested.';
    backgroundUnloadStarted = result.load_status === 'unloading';

    if (backgroundUnloadStarted) {
      const finalState = await waitForModelOperation(operation);
      if (finalState.status === 'failed') throw new Error(finalState.message || 'Model unload failed.');
      runtimeElement.textContent = finalState.message || 'Model unloaded.';
    }
  } catch (error) {
    const backendOwnsWork = backgroundUnloadStarted
      || (operation && await modelBackendOwnsWork(operation));
    if (backendOwnsWork) {
      try {
        const finalState = await settleAcceptedModelWork(
          operation,
          'The unload operation finished; refresh status to verify model state.'
        );
        if (finalState.status === 'failed') {
          outcome = 'failed';
          failureMessage = finalState.message || error.message || 'Model unload failed.';
        }
      } catch (waitError) {
        runtimeElement.textContent = waitError.message || String(waitError);
      }
    } else if (operation?.cancelRequested || error?.name === 'AbortError') {
      runtimeElement.textContent = 'Model unload cancelled before native cleanup.';
    } else {
      outcome = 'failed';
      failureMessage = error.message || String(error);
      runtimeElement.textContent = failureMessage;
    }
  } finally {
    if (operation) {
      try {
        await finalizeModelOperation(operation, outcome, failureMessage);
      } catch (error) {
        console.error('Could not finalize model unload operation:', error);
      }
    }
    modelActionPending = false;
    updateModelActionButtons();
  }
}

/**
 * Restores the current chat history and its persisted retrieval metadata.
 *
 * @param {Object} [options] - Optional configuration values.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function restoreHistory({clear = false} = {}) {
  const historyResponse = await fetchWithTimeout(
    `/api/history?session_id=${encodeURIComponent(sessionId)}`
  );
  if (!historyResponse.ok) throw new Error('Could not restore conversation history.');

  const history = await historyResponse.json();
  if (clear) {
    resetChatScrollFollow();
    messagesElement.replaceChildren();
    welcomeElement.hidden = false;
  }
  setThinking(history.thinking_enabled);
  if (history.messages.length) {
    welcomeElement.hidden = true;
    for (const item of history.messages) {
      const message = addMessage(item.role, item.content, item.index, {
        sources: item.sources || [], sourceInfo: item.source_info || null,
        stats: item.stats || null, thinking: item.thinking || '',
        plagiarismFindings: item.plagiarism_findings || null
      });
      updateMessage(message, true);
    }
    scrollToBottom();
  }
}

let systemPromptSaveTimer = null;
let systemPromptSaveQueue = Promise.resolve();
let lastSavedSystemPrompt = null;
let lastSavedPromptWasEdited = false;
let systemPromptModelRevision = null;
let systemPromptUserEdited = false;

/**
 * Loads the system prompt associated with the active model and chat.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function loadSystemPrompt() {
  if (!systemPromptInput) return;
  const requestedSessionId = sessionId;
  const response = await fetchWithTimeout(
    `/api/settings/system-prompt?session_id=${encodeURIComponent(requestedSessionId)}`
  );
  const result = await readApiJson(response, 'Could not load the system prompt setting.');
  const responseRevision = Number(result.revision);
  if (requestedSessionId !== sessionId) return;
  if (
    Number.isFinite(responseRevision)
    && Number.isFinite(Number(systemPromptModelRevision))
    && responseRevision < Number(systemPromptModelRevision)
  ) return;
  const prompt = typeof result.base_system_prompt === 'string'
    ? result.base_system_prompt
    : (typeof result.system_prompt === 'string' ? result.system_prompt : '');
  systemPromptInput.value = prompt;
  lastSavedSystemPrompt = prompt;
  systemPromptUserEdited = Boolean(result.user_edited);
  lastSavedPromptWasEdited = systemPromptUserEdited;
  systemPromptModelRevision = Number.isFinite(Number(result.revision)) ? Number(result.revision) : null;
  const promptState = systemPromptUserEdited
    ? 'Edited for this chat'
    : (result.template_system_prompt ? 'Template' : (prompt ? 'Default instructions' : 'Empty'));
  updateSystemPromptStatus(Boolean(result.include_documents), promptState);
}

/**
 * Persists the current editable system prompt for the active chat session.
 *
 * @param {Object} [options] - Optional configuration values.
 * @returns {Promise<*>} Resolves with the operation result.
 * @throws {Error} If the operation cannot complete.
 */
async function persistSystemPrompt({force = false} = {}) {
  if (!systemPromptInput) return;
  clearTimeout(systemPromptSaveTimer);
  const value = systemPromptInput.value;
  const requestedSessionId = sessionId;
  const requestedModelRevision = systemPromptModelRevision;
  if (
    !force && value === lastSavedSystemPrompt
    && (lastSavedPromptWasEdited || !systemPromptUserEdited)
  ) return systemPromptSaveQueue;
  systemPromptSaveQueue = systemPromptSaveQueue.catch(() => {}).then(async () => {
    if (
      !force && value === lastSavedSystemPrompt
      && (lastSavedPromptWasEdited || !systemPromptUserEdited)
    ) return;
    const response = await fetch('/api/settings/system-prompt', {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        system_prompt: value,
        session_id: requestedSessionId,
        model_revision: requestedModelRevision
      })
    });
    const result = await readApiJson(response, 'Could not save system prompt.');
    if (
      requestedSessionId !== sessionId
      || requestedModelRevision !== systemPromptModelRevision
    ) return;
    const savedPrompt = typeof result.base_system_prompt === 'string'
      ? result.base_system_prompt
      : (typeof result.system_prompt === 'string' ? result.system_prompt : value);
    lastSavedSystemPrompt = savedPrompt;
    lastSavedPromptWasEdited = Boolean(result.user_edited ?? true);
    if (systemPromptInput.value === value && savedPrompt !== value) {
      systemPromptInput.value = savedPrompt;
    }
    systemPromptUserEdited = Boolean(result.user_edited ?? true);
    if (Number.isFinite(Number(result.revision))) systemPromptModelRevision = Number(result.revision);
    if (systemPromptInput.value === lastSavedSystemPrompt) {
      updateSystemPromptStatus(Boolean(result.include_documents), savedPrompt ? 'Saved' : 'Empty');
    }
  });
  try {
    await systemPromptSaveQueue;
  } catch (error) {
    if (systemPromptStatus) systemPromptStatus.textContent = 'Save failed';
    throw error;
  }
}

/**
 * Updates the system-prompt status indicator for the active Knowledge mode.
 *
 * @param {boolean} knowledgeEnabled - Knowledge Enabled passed to this operation.
 * @param {Object} promptState - Prompt State passed to this operation.
 * @returns {void} No value.
 */
function updateSystemPromptStatus(knowledgeEnabled, promptState) {
  if (!systemPromptStatus) return;
  const knowledgeMode = knowledgeEnabled ? 'Knowledge enabled' : 'Knowledge disabled';
  systemPromptStatus.textContent = `${knowledgeMode} · ${promptState || (systemPromptInput?.value ? 'Ready' : 'Empty')}`;
}

/**
 * Restores the template-derived system prompt for the active Knowledge mode.
 *
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function resetSystemPromptToTemplate({silent = false} = {}) {
  if (!systemPromptInput || !resetSystemPromptButton) return false;
  const requestedSessionId = sessionId;
  const requestedModelRevision = systemPromptModelRevision;
  clearTimeout(systemPromptSaveTimer);
  systemPromptSaveTimer = null;
  resetSystemPromptButton.disabled = true;
  try {
    // Let any already-started autosave finish before deleting the override.
    await systemPromptSaveQueue.catch(() => {});
    if (requestedSessionId !== sessionId || requestedModelRevision !== systemPromptModelRevision) return;

    const query = new URLSearchParams({session_id: requestedSessionId});
    if (Number.isFinite(Number(requestedModelRevision))) {
      query.set('model_revision', String(requestedModelRevision));
    }
    const response = await fetchWithTimeout(`/api/settings/system-prompt?${query}`, {
      method: 'DELETE'
    });
    const result = await readApiJson(response, 'Could not restore the template system prompt.');
    if (requestedSessionId !== sessionId || requestedModelRevision !== systemPromptModelRevision) return;

    const restoredPrompt = typeof result.base_system_prompt === 'string'
      ? result.base_system_prompt
      : (typeof result.system_prompt === 'string' ? result.system_prompt : '');
    systemPromptInput.value = restoredPrompt;
    lastSavedSystemPrompt = restoredPrompt;
    lastSavedPromptWasEdited = false;
    systemPromptUserEdited = false;
    if (Number.isFinite(Number(result.revision))) systemPromptModelRevision = Number(result.revision);
    const stateLabel = result.template_system_prompt
      ? 'Template restored'
      : 'Default instructions restored';
    updateSystemPromptStatus(Boolean(result.include_documents), stateLabel);
    return true;
  } catch (error) {
    if (!silent) {
      if (systemPromptStatus) systemPromptStatus.textContent = 'Restore failed';
      runtimeElement.textContent = error.message || String(error);
      return false;
    }
    throw error;
  } finally {
    resetSystemPromptButton.disabled = false;
  }
}

/**
 * Schedules persistence of the edited system prompt.
 *
 * @returns {void} No value.
 */
function scheduleSystemPromptSave() {
  systemPromptUserEdited = true;
  if (systemPromptStatus) systemPromptStatus.textContent = 'Unsaved changes';
  clearTimeout(systemPromptSaveTimer);
  systemPromptSaveTimer = setTimeout(() => {
    persistSystemPrompt().catch(error => {
      runtimeElement.textContent = error.message || String(error);
    });
  }, 350);
}


/**
 * Synchronizes the prompt editor with the current model and session state.
 *
 * @param {string} status - Current model or operation status.
 * @returns {Promise<void>} Resolves when the operation completes.
 * @throws {Error} If the operation cannot complete.
 */
async function syncSystemPromptFromLoadedModel(status) {
  if (!systemPromptInput || status.load_status !== 'ready' || !status.loaded) return;
  const revision = Number(status.system_prompt_revision);
  if (!Number.isFinite(revision) || revision === systemPromptModelRevision) return;

  // A new model always starts a new prompt session. Cancel delayed saves and
  // let any in-flight save finish; its old model_revision is rejected by the
  // server if it arrives after the new template has been published.
  clearTimeout(systemPromptSaveTimer);
  systemPromptSaveTimer = null;
  try { await systemPromptSaveQueue; } catch (_) { /* stale edit is discarded */ }
  systemPromptUserEdited = false;
  await loadSystemPrompt();
}

