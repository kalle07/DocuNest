"""Knowledge API routes grouped by source, library and operations."""

from fastapi import APIRouter

from .common import (
    _knowledge_service,
)

from .sources import (
    _native_knowledge_dialog,
    _safe_import_filename,
    _hash_file,
    _existing_import_name,
    _commit_import_copy,
    _collect_import_sources,
    _copy_local_sources_to_imports,
    knowledge_status,
    knowledge_rename_import,
    knowledge_import_paths,
    knowledge_import_local_paths,
    knowledge_helper_import_pending,
    knowledge_helper_import_ack,
    knowledge_upload,
    knowledge_resolve_import,
    knowledge_cancel_import,
    knowledge_scan,
    knowledge_browse,
    knowledge_open_document,
)

from .libraries import (
    knowledge_list_libraries,
    knowledge_default_library_for_embedder,
    knowledge_create_library_from_selection,
    knowledge_create_library,
    knowledge_assign_empty_library_embedder,
    knowledge_activate_library,
    knowledge_rename_library,
    knowledge_delete_library,
    knowledge_clear_library,
    knowledge_library_tree,
    knowledge_create_topic,
    knowledge_rename_topic,
    knowledge_delete_topics,
    knowledge_delete_topic,
    knowledge_remove_document,
    knowledge_transfer_topic,
    knowledge_transfer_document,
)

from .operations import (
    knowledge_list_embedders,
    knowledge_embedder_unregistration_preview,
    knowledge_unregister_embedder,
    knowledge_register_embedder,
    knowledge_load_embedder,
    knowledge_unload_embedder,
    knowledge_load_reranker,
    knowledge_unload_reranker,
    knowledge_garbage_collect,
    knowledge_vector_maintenance,
    knowledge_ingest,
    knowledge_cancel_job,
    knowledge_retrieval,
    knowledge_job,
    knowledge_get_chat_settings,
    knowledge_save_chat_settings,
)

from .sources import router as sources_router
from .libraries import router as libraries_router
from .operations import router as operations_router

router = APIRouter()
router.include_router(sources_router)
router.include_router(libraries_router)
router.include_router(operations_router)

__all__ = [
    'router',
    '_knowledge_service',
    '_native_knowledge_dialog',
    '_safe_import_filename',
    '_hash_file',
    '_existing_import_name',
    '_commit_import_copy',
    '_collect_import_sources',
    '_copy_local_sources_to_imports',
    'knowledge_activate_library',
    'knowledge_assign_empty_library_embedder',
    'knowledge_browse',
    'knowledge_cancel_job',
    'knowledge_clear_library',
    'knowledge_create_library',
    'knowledge_create_library_from_selection',
    'knowledge_create_topic',
    'knowledge_default_library_for_embedder',
    'knowledge_delete_library',
    'knowledge_delete_topic',
    'knowledge_delete_topics',
    'knowledge_garbage_collect',
    'knowledge_get_chat_settings',
    'knowledge_import_paths',
    'knowledge_import_local_paths',
    'knowledge_helper_import_pending',
    'knowledge_helper_import_ack',
    'knowledge_resolve_import',
    'knowledge_cancel_import',
    'knowledge_ingest',
    'knowledge_job',
    'knowledge_library_tree',
    'knowledge_list_embedders',
    'knowledge_embedder_unregistration_preview',
    'knowledge_list_libraries',
    'knowledge_load_embedder',
    'knowledge_load_reranker',
    'knowledge_register_embedder',
    'knowledge_unregister_embedder',
    'knowledge_remove_document',
    'knowledge_rename_import',
    'knowledge_rename_library',
    'knowledge_rename_topic',
    'knowledge_retrieval',
    'knowledge_save_chat_settings',
    'knowledge_scan',
    'knowledge_open_document',
    'knowledge_status',
    'knowledge_transfer_document',
    'knowledge_transfer_topic',
    'knowledge_unload_embedder',
    'knowledge_unload_reranker',
    'knowledge_upload',
    'knowledge_vector_maintenance',
]
