"""Exact same-document overlap detection and lossless passage stitching."""

from __future__ import annotations

from typing import Any


class ChunkOverlapMixin:
    """Focused retrieval responsibilities for ChunkOverlapMixin."""

    @staticmethod
    def _valid_chunk_range(item: dict[str, Any]) -> tuple[int, int] | None:
        """Return source offsets only when they exactly describe the stored text."""
        value = str(item.get("text") or "")
        try:
            start = int(item.get("char_start"))
            end = int(item.get("char_end"))
        except (TypeError, ValueError):
            return None
        if start < 0 or end < start or end - start != len(value):
            return None
        return start, end


    @classmethod
    def _chunks_have_significant_overlap(
        cls,
        left: dict[str, Any],
        right: dict[str, Any],
        *,
        threshold: float = 0.80,
    ) -> bool:
        """Check exact contiguous overlap after reranking, never across documents.

        When source offsets are present, compare only the raw-text slices that
        occupy the same source interval. This avoids mistaking a repeated phrase
        elsewhere in the document for an overlap. Older rows without offsets use
        exact containment or a contiguous suffix/prefix match.
        """
        left_document = str(left.get("document_id") or "")
        right_document = str(right.get("document_id") or "")
        if not left_document or left_document != right_document:
            return False

        left_text = str(left.get("text") or "")
        right_text = str(right.get("text") or "")
        if not left_text or not right_text:
            return False

        left_range = cls._valid_chunk_range(left)
        right_range = cls._valid_chunk_range(right)
        if left_range is not None and right_range is not None:
            overlap_start = max(left_range[0], right_range[0])
            overlap_end = min(left_range[1], right_range[1])
            overlap_length = overlap_end - overlap_start
            if overlap_length <= 0:
                return False
            left_slice = left_text[
                overlap_start - left_range[0]:overlap_end - left_range[0]
            ]
            right_slice = right_text[
                overlap_start - right_range[0]:overlap_end - right_range[0]
            ]
            if left_slice != right_slice:
                return False
            return overlap_length / min(len(left_text), len(right_text)) > threshold

        # Compatibility path for older vector rows without usable offsets.
        # Use exact string containment and suffix/prefix comparison only; never
        # fuzzy-match text. The normal indexed path above compares source slices.
        if left_text in right_text or right_text in left_text:
            return True
        overlap = max(
            cls._longest_suffix_prefix_overlap(left_text, right_text),
            cls._longest_suffix_prefix_overlap(right_text, left_text),
        )
        return overlap / min(len(left_text), len(right_text)) > threshold


    @staticmethod
    def _longest_suffix_prefix_overlap(left: str, right: str) -> int:
        """Return the longest exact suffix/prefix match in linear time."""
        maximum = min(len(left), len(right))
        if maximum == 0:
            return 0

        pattern = right[:maximum]
        prefix_lengths = [0] * maximum
        matched = 0
        for index in range(1, maximum):
            while matched and pattern[index] != pattern[matched]:
                matched = prefix_lengths[matched - 1]
            if pattern[index] == pattern[matched]:
                matched += 1
            prefix_lengths[index] = matched

        matched = 0
        for character in left[-maximum:]:
            while matched and character != pattern[matched]:
                matched = prefix_lengths[matched - 1]
            if character == pattern[matched]:
                matched += 1
        return matched


    @classmethod
    def _stitch_chunk_group(
        cls, members: list[dict[str, Any]],
    ) -> tuple[str, int | None, int | None] | None:
        """Build the exact union text for an overlap group without reranking it."""
        if not members:
            return None

        ranges = [cls._valid_chunk_range(item) for item in members]
        if all(value is not None for value in ranges):
            concrete_ranges = [value for value in ranges if value is not None]
            start = min(value[0] for value in concrete_ranges)
            end = max(value[1] for value in concrete_ranges)
            if end <= start:
                return None
            merged_chars: list[str | None] = [None] * (end - start)
            for item, (item_start, item_end) in zip(members, concrete_ranges):
                value = str(item.get("text") or "")
                offset = item_start - start
                for index, character in enumerate(value):
                    target_index = offset + index
                    existing = merged_chars[target_index]
                    if existing is not None and existing != character:
                        return None
                    merged_chars[target_index] = character
            if any(character is None for character in merged_chars):
                return None
            return "".join(character or "" for character in merged_chars), start, end

        # Older rows without offsets can only be combined when containment or
        # an exact suffix/prefix match determines the resulting text safely.
        merged_text = str(members[0].get("text") or "")
        for item in members[1:]:
            next_text = str(item.get("text") or "")
            if not next_text:
                continue
            if next_text in merged_text:
                continue
            if merged_text in next_text:
                merged_text = next_text
                continue
            forward_overlap = cls._longest_suffix_prefix_overlap(merged_text, next_text)
            reverse_overlap = cls._longest_suffix_prefix_overlap(next_text, merged_text)
            minimum_length = min(len(merged_text), len(next_text))
            if forward_overlap / minimum_length > 0.80:
                merged_text += next_text[forward_overlap:]
            elif reverse_overlap / minimum_length > 0.80:
                merged_text = next_text + merged_text[reverse_overlap:]
            else:
                return None
        return merged_text, None, None
