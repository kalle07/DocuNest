"""Text-position based table detection for PDFs without relying on drawn lines.

The detector looks for repeated column alignment across closely spaced text
blocks. Horizontal rules and other vector drawings are deliberately ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class _TextLine:
    """One text line belonging to a PyMuPDF text block."""

    block_no: int
    line_no: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(0.1, self.y1 - self.y0)

    @property
    def key(self) -> Tuple[int, int]:
        return self.block_no, self.line_no


@dataclass
class _VisualLine:
    """Text-block lines sharing approximately the same vertical position."""

    spans: List[_TextLine]
    y0: float
    y1: float

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass
class _TextBlock:
    """A complete PyMuPDF text block, retaining its original line grouping."""

    block_no: int
    lines: List[_TextLine]

    @property
    def x0(self) -> float:
        return min(line.x0 for line in self.lines)

    @property
    def y0(self) -> float:
        return min(line.y0 for line in self.lines)

    @property
    def x1(self) -> float:
        return max(line.x1 for line in self.lines)

    @property
    def y1(self) -> float:
        return max(line.y1 for line in self.lines)

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in sorted(self.lines, key=lambda item: item.y0))


@dataclass
class _TableCandidate:
    """Internal spatial candidate before raw-table serialization."""

    raw_table: Dict[str, Any]
    bbox: Tuple[float, float, float, float]
    row_count: int
    column_count: int
    score: float


class TextPositionTableDetector:
    """Detect tables from repeated text-block positions and their relationships.

    This detector never calls ``Page.find_tables`` and never inspects vector
    drawing lines. It uses repeated left/right alignment, text-block grouping,
    and row-position patterns to infer the logical grid.
    """

    # Text blocks on the same printed row can differ slightly in their y origin.
    VISUAL_LINE_TOLERANCE = 2.8
    # A stable column may be left-aligned or right-aligned, depending on content.
    COLUMN_EDGE_TOLERANCE = 5.5
    COLUMN_OVERLAP_RATIO = 0.62
    # Tables with regular line spacing may contain wrapped labels between rows.
    MAX_ROW_GAP = 45.0
    HEADER_LOOKBACK = 120.0

    _DATE_RE = re.compile(
        r"^\d{1,2}\.\s*\d{1,2}(?:\.\d{2,4})?$|^\d{1,2}\.\d{4}$"
    )
    _NUMBER_RE = re.compile(
        r"^[+-]?(?:\d+|\d{1,3}(?:[ .]\d{3})+)(?:[,\.]\d+)?$"
    )

    def detect(self, page: Any) -> List[Dict[str, Any]]:
        """Return inferred raw tables in the same shape as ``make_raw_table``."""
        words = page.get_text("words")
        if not words:
            return []

        text_lines = self._build_text_lines(words)
        if len(text_lines) < 3:
            return []

        visual_lines = self._group_visual_lines(text_lines)
        text_blocks = self._build_text_blocks(text_lines)
        if not visual_lines or not text_blocks:
            return []

        candidates: List[_TableCandidate] = []
        numeric_runs = self._group_numeric_rows(visual_lines)
        for run in numeric_runs:
            candidate = self._build_numeric_candidate(
                page, run, visual_lines, text_lines, text_blocks
            )
            if candidate is not None:
                candidates.append(candidate)

        # Non-numeric tables are still detectable from repeated spatial column
        # relationships. Only attempt this when the numeric path did not already
        # cover the same region.
        generic_runs = self._group_multi_column_rows(visual_lines)
        for run in generic_runs:
            candidate = self._build_generic_candidate(
                page, run, visual_lines, text_lines, text_blocks
            )
            if candidate is None:
                continue
            if any(self._overlap_ratio(candidate.bbox, item.bbox) >= 0.80 for item in candidates):
                continue
            candidates.append(candidate)

        candidates.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
        return [candidate.raw_table for candidate in candidates]

    def _build_text_lines(self, words: Sequence[Sequence[Any]]) -> List[_TextLine]:
        grouped: Dict[Tuple[int, int], List[Sequence[Any]]] = {}
        for word in words:
            if len(word) < 8:
                continue
            block_no = int(word[5])
            line_no = int(word[6])
            grouped.setdefault((block_no, line_no), []).append(word)

        result: List[_TextLine] = []
        for (block_no, line_no), items in grouped.items():
            items.sort(key=lambda item: (float(item[0]), int(item[7])))
            parts: List[str] = []
            previous = None
            for item in items:
                if previous is not None:
                    gap = float(item[0]) - float(previous[2])
                    average_height = (
                        (float(previous[3]) - float(previous[1]))
                        + (float(item[3]) - float(item[1]))
                    ) / 2.0
                    if gap > max(1.0, average_height * 0.10):
                        parts.append(" ")
                parts.append(str(item[4]))
                previous = item

            result.append(
                _TextLine(
                    block_no=block_no,
                    line_no=line_no,
                    x0=min(float(item[0]) for item in items),
                    y0=min(float(item[1]) for item in items),
                    x1=max(float(item[2]) for item in items),
                    y1=max(float(item[3]) for item in items),
                    text="".join(parts).strip(),
                )
            )

        return sorted(result, key=lambda item: (item.y0, item.x0, item.block_no, item.line_no))

    def _group_visual_lines(self, lines: Sequence[_TextLine]) -> List[_VisualLine]:
        groups: List[List[_TextLine]] = []
        centers: List[float] = []

        for line in lines:
            match_index: Optional[int] = None
            # Search only recent groups because lines are already y-sorted.
            for index in range(len(groups) - 1, max(-1, len(groups) - 8), -1):
                if abs(line.center_y - centers[index]) <= self.VISUAL_LINE_TOLERANCE:
                    match_index = index
                    break
            if match_index is None:
                groups.append([line])
                centers.append(line.center_y)
            else:
                groups[match_index].append(line)
                centers[match_index] = sum(item.center_y for item in groups[match_index]) / len(groups[match_index])

        visual: List[_VisualLine] = []
        for group in groups:
            group.sort(key=lambda item: item.x0)
            visual.append(
                _VisualLine(
                    spans=group,
                    y0=min(item.y0 for item in group),
                    y1=max(item.y1 for item in group),
                )
            )
        return sorted(visual, key=lambda item: item.center_y)

    def _build_text_blocks(self, lines: Sequence[_TextLine]) -> List[_TextBlock]:
        """Split PyMuPDF text blocks into spatial cell-like groups.

        PyMuPDF may place an entire table row in one text block while storing
        every visual column as a separate line. Therefore block number alone
        is not a cell boundary. Lines are kept together only when their x
        positions repeat, which preserves wrapped / vertically merged cells
        without combining neighbouring columns.
        """
        grouped: Dict[int, List[_TextLine]] = {}
        for line in lines:
            grouped.setdefault(line.block_no, []).append(line)

        result: List[_TextBlock] = []
        for block_no, block_lines in sorted(grouped.items()):
            cell_groups: List[List[_TextLine]] = []
            for line in sorted(block_lines, key=lambda item: (item.y0, item.x0)):
                matching_group: Optional[List[_TextLine]] = None
                for cell_group in cell_groups:
                    previous = cell_group[-1]
                    if self._same_spatial_column(line, previous):
                        matching_group = cell_group
                        break
                if matching_group is None:
                    cell_groups.append([line])
                else:
                    matching_group.append(line)

            result.extend(
                _TextBlock(
                    block_no=block_no,
                    lines=sorted(cell_group, key=lambda item: (item.y0, item.x0)),
                )
                for cell_group in cell_groups
            )
        return result

    def _same_spatial_column(self, first: _TextLine, second: _TextLine) -> bool:
        if abs(first.x0 - second.x0) <= self.COLUMN_EDGE_TOLERANCE:
            return True
        if abs(first.x1 - second.x1) <= self.COLUMN_EDGE_TOLERANCE:
            return True
        overlap = max(0.0, min(first.x1, second.x1) - max(first.x0, second.x0))
        min_width = max(1.0, min(first.x1 - first.x0, second.x1 - second.x0))
        return overlap / min_width >= self.COLUMN_OVERLAP_RATIO

    def _group_numeric_rows(self, visual_lines: Sequence[_VisualLine]) -> List[List[_VisualLine]]:
        rows = [
            line
            for line in visual_lines
            if sum(self._is_numeric_cell(span.text) for span in line.spans) >= 2
        ]
        return self._group_rows(rows)

    def _group_multi_column_rows(self, visual_lines: Sequence[_VisualLine]) -> List[List[_VisualLine]]:
        # Two-column tables are valid as well; repeated alignment across at
        # least three rows distinguishes them from ordinary one-off text lines.
        rows = [line for line in visual_lines if len(line.spans) >= 2]
        return self._group_rows(rows)

    def _group_rows(self, rows: Sequence[_VisualLine]) -> List[List[_VisualLine]]:
        if not rows:
            return []
        ordered = sorted(rows, key=lambda item: item.center_y)
        groups: List[List[_VisualLine]] = [[ordered[0]]]
        for current in ordered[1:]:
            previous = groups[-1][-1]
            if current.center_y - previous.center_y <= self.MAX_ROW_GAP:
                groups[-1].append(current)
            else:
                groups.append([current])
        return [group for group in groups if len(group) >= 3]

    def _build_numeric_candidate(
        self,
        page: Any,
        body_rows: List[_VisualLine],
        all_visual_lines: Sequence[_VisualLine],
        all_text_lines: Sequence[_TextLine],
        text_blocks: Sequence[_TextBlock],
    ) -> Optional[_TableCandidate]:
        body_top = min(line.y0 for line in body_rows)
        body_bottom = max(line.y1 for line in body_rows)
        header_lines = [
            line
            for line in all_visual_lines
            if body_top - self.HEADER_LOOKBACK <= line.center_y < body_top
            and len(line.spans) >= 3
        ]

        included_visual_lines = [
            line for line in all_visual_lines
            if body_top - self.HEADER_LOOKBACK <= line.center_y <= body_bottom + 25.0
            and (line.center_y >= body_top - 0.1 or line in header_lines)
        ]
        columns = self._infer_columns(included_visual_lines, body_top, body_bottom)
        if len(columns) < 2:
            return None

        # Each numeric row must populate at least two distinct inferred columns.
        mapped_data_rows: List[Tuple[_VisualLine, List[int]]] = []
        for line in body_rows:
            occupied = {
                self._nearest_column(span.center_x, columns)
                for span in line.spans
                if self._is_numeric_cell(span.text)
            }
            if len(occupied) >= 2:
                mapped_data_rows.append((line, sorted(occupied)))
        if len(mapped_data_rows) < 3:
            return None

        return self._assemble_candidate(
            page=page,
            row_lines=[item[0] for item in mapped_data_rows],
            columns=columns,
            header_lines=header_lines,
            body_top=body_top,
            body_bottom=body_bottom,
            all_text_lines=all_text_lines,
            text_blocks=text_blocks,
            numeric_mode=True,
        )

    def _build_generic_candidate(
        self,
        page: Any,
        row_run: List[_VisualLine],
        all_visual_lines: Sequence[_VisualLine],
        all_text_lines: Sequence[_TextLine],
        text_blocks: Sequence[_TextBlock],
    ) -> Optional[_TableCandidate]:
        body_top = min(line.y0 for line in row_run)
        body_bottom = max(line.y1 for line in row_run)
        columns = self._infer_columns(row_run, body_top, body_bottom)
        if len(columns) < 2:
            return None

        populated_rows: List[_VisualLine] = []
        for line in row_run:
            occupied = {
                self._nearest_column(span.center_x, columns)
                for span in line.spans
            }
            if len(occupied) >= 2:
                populated_rows.append(line)
        if len(populated_rows) < 3:
            return None

        # A generic (non-numeric) table can have a multi-line text header.
        # Look immediately above the body for lines occupying at least two
        # of the inferred columns. Only the last close, contiguous group is
        # treated as the header; remote aligned page text is excluded.
        possible_headers = [
            line for line in all_visual_lines
            if body_top - self.HEADER_LOOKBACK <= line.center_y < body_top
            and len({
                self._nearest_column(span.center_x, columns)
                for span in line.spans
            }) >= 2
        ]
        header_lines: List[_VisualLine] = []
        if possible_headers:
            possible_headers.sort(key=lambda item: item.center_y)
            nearest_header = possible_headers[-1]
            if body_top - nearest_header.center_y <= self.MAX_ROW_GAP * 1.5:
                header_lines = [nearest_header]
                for candidate in reversed(possible_headers[:-1]):
                    if header_lines[0].center_y - candidate.center_y > 22.0:
                        break
                    header_lines.insert(0, candidate)

        return self._assemble_candidate(
            page=page,
            row_lines=populated_rows,
            columns=columns,
            header_lines=header_lines,
            body_top=body_top,
            body_bottom=body_bottom,
            all_text_lines=all_text_lines,
            text_blocks=text_blocks,
            numeric_mode=False,
        )

    def _infer_columns(
        self,
        visual_lines: Sequence[_VisualLine],
        body_top: float,
        body_bottom: float,
    ) -> List[float]:
        spans = [span for line in visual_lines for span in line.spans]
        if len(spans) < 6:
            return []

        parent = list(range(len(spans)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(first: int, second: int) -> None:
            root_a = find(first)
            root_b = find(second)
            if root_a != root_b:
                parent[root_b] = root_a

        for first_index, first in enumerate(spans):
            for second_index in range(first_index + 1, len(spans)):
                second = spans[second_index]
                if first.key == second.key or abs(first.center_y - second.center_y) <= self.VISUAL_LINE_TOLERANCE:
                    continue

                left_aligned = abs(first.x0 - second.x0) <= self.COLUMN_EDGE_TOLERANCE
                right_aligned = abs(first.x1 - second.x1) <= self.COLUMN_EDGE_TOLERANCE
                overlap = max(0.0, min(first.x1, second.x1) - max(first.x0, second.x0))
                min_width = max(1.0, min(first.x1 - first.x0, second.x1 - second.x0))
                overlap_aligned = overlap / min_width >= self.COLUMN_OVERLAP_RATIO

                if left_aligned or right_aligned or overlap_aligned:
                    union(first_index, second_index)

        components: Dict[int, List[_TextLine]] = {}
        for index, span in enumerate(spans):
            components.setdefault(find(index), []).append(span)

        column_centers: List[float] = []
        for component in components.values():
            body_items = [
                item for item in component
                if body_top - 1.0 <= item.center_y <= body_bottom + 2.0
            ]
            unique_rows = self._unique_vertical_positions(item.center_y for item in body_items)
            if len(unique_rows) < 3:
                continue
            column_centers.append(float(median(item.center_x for item in body_items)))

        column_centers.sort()
        deduplicated: List[float] = []
        for center in column_centers:
            if not deduplicated or center - deduplicated[-1] > 15.0:
                deduplicated.append(center)
            else:
                deduplicated[-1] = (deduplicated[-1] + center) / 2.0

        # A practical upper bound prevents dense paragraph layouts from being
        # misinterpreted as extremely wide tables.
        if len(deduplicated) > 16:
            return []
        return deduplicated

    @staticmethod
    def _unique_vertical_positions(values: Iterable[float], tolerance: float = 2.8) -> List[float]:
        result: List[float] = []
        for value in sorted(values):
            if not result or abs(value - result[-1]) > tolerance:
                result.append(value)
            else:
                result[-1] = (result[-1] + value) / 2.0
        return result

    @staticmethod
    def _nearest_column(x: float, columns: Sequence[float]) -> int:
        return min(range(len(columns)), key=lambda index: abs(columns[index] - x))

    @staticmethod
    def _column_for_span(x0: float, x1: float, edges: Sequence[float]) -> int:
        """Assign a text span to the grid column it occupies most."""
        overlaps = [
            max(0.0, min(x1, edges[index + 1]) - max(x0, edges[index]))
            for index in range(len(edges) - 1)
        ]
        if not overlaps or max(overlaps) <= 0.0:
            center = (x0 + x1) / 2.0
            return min(
                range(len(edges) - 1),
                key=lambda index: abs(center - (edges[index] + edges[index + 1]) / 2.0),
            )
        best_index = max(range(len(overlaps)), key=lambda index: overlaps[index])
        # Text headings can be centered over two neighbouring columns. When
        # the overlap is almost equal, keep the heading in its leftmost cell.
        for index in range(best_index):
            if overlaps[index] >= overlaps[best_index] - 4.0:
                return index
        return best_index

    def _assemble_candidate(
        self,
        page: Any,
        row_lines: Sequence[_VisualLine],
        columns: Sequence[float],
        header_lines: Sequence[_VisualLine],
        body_top: float,
        body_bottom: float,
        all_text_lines: Sequence[_TextLine],
        text_blocks: Sequence[_TextBlock],
        numeric_mode: bool,
    ) -> Optional[_TableCandidate]:
        row_lines = sorted(row_lines, key=lambda item: item.center_y)
        row_starts = [min(span.y0 for span in line.spans if numeric_mode and self._is_numeric_cell(span.text))
                      if numeric_mode else line.y0 for line in row_lines]
        row_centers = [line.center_y for line in row_lines]
        if len(row_lines) < 3 or len(columns) < 2:
            return None

        header_keys = {
            span.key for line in header_lines for span in line.spans
        }
        header_lines = sorted(header_lines, key=lambda item: item.center_y)
        has_header = bool(header_lines)

        included_lines = [
            line for line in all_text_lines
            if body_top - self.HEADER_LOOKBACK <= line.center_y <= body_bottom + 25.0
            and (line.center_y >= body_top - 0.1 or line.key in header_keys)
        ]
        if not included_lines:
            return None

        # Expand the inferred text area to complete PyMuPDF text-block bounds.
        # A PDF may store all cells in one visual row as a single text block;
        # that block rectangle can be wider/taller than its individual word
        # spans. Include its full bounds so PageProcessor can suppress it from
        # ordinary text output after the table has been extracted.
        source_body_blocks: List[Sequence[Any]] = []
        for block in page.get_text("blocks"):
            if (
                len(block) < 5
                or not isinstance(block[4], str)
                or not block[4].strip()
            ):
                continue
            block_y0 = float(block[1])
            block_y1 = float(block[3])
            overlaps_row_anchor = any(
                block_y0 - 2.0 <= center <= block_y1 + 2.0
                for center in row_centers
            )
            is_row_group_prefix = any(
                0.0 <= row_top - block_y1 <= 12.0
                for row_top in row_starts
            )
            if overlaps_row_anchor or is_row_group_prefix:
                source_body_blocks.append(block)

        table_x0 = min(line.x0 for line in included_lines)
        table_x1 = max(line.x1 for line in included_lines)
        if source_body_blocks:
            table_x0 = min(table_x0, min(float(block[0]) for block in source_body_blocks))
            table_x1 = max(table_x1, max(float(block[2]) for block in source_body_blocks))
        if table_x1 <= table_x0:
            return None

        x_edges = [table_x0]
        x_edges.extend((columns[index] + columns[index + 1]) / 2.0 for index in range(len(columns) - 1))
        x_edges.append(table_x1)
        for index in range(1, len(x_edges)):
            if x_edges[index] <= x_edges[index - 1] + 1.0:
                return None

        header_text: List[List[str]] = [[] for _ in columns]
        for visual_line in header_lines:
            for span in visual_line.spans:
                col = self._column_for_span(span.x0, span.x1, x_edges)
                header_text[col].append(span.text.strip())

        # Keep source reading order while avoiding empty fragments.
        header_row = [" ".join(part for part in cell if part) or None for cell in header_text]
        if has_header and header_row and header_row[0] is not None:
            for col_index, header in enumerate(header_row):
                if header:
                    continue
                body_texts = [
                    line.text.strip()
                    for line in included_lines
                    if line.center_y >= body_top - 0.1
                    and self._column_for_span(line.x0, line.x1, x_edges) == col_index
                ]
                if any(self._looks_like_date_or_period(text) for text in body_texts):
                    header_row[col_index] = "Zeitraum"
                else:
                    header_row[col_index] = f"Spalte {col_index + 1}"

        data_top = min(row_starts)
        data_bottom = max(max(span.y1 for span in line.spans) for line in row_lines)
        if source_body_blocks:
            data_bottom = max(data_bottom, max(float(block[3]) for block in source_body_blocks))
        if has_header:
            table_top = min(span.y0 for line in header_lines for span in line.spans)
            y_edges = [table_top, data_top]
        else:
            table_top = data_top
            y_edges = [data_top]

        for first, second in zip(row_centers, row_centers[1:]):
            y_edges.append((first + second) / 2.0)
        y_edges.append(data_bottom)
        if len(y_edges) != len(row_lines) + (2 if has_header else 1):
            return None
        if any(y_edges[index + 1] <= y_edges[index] + 0.2 for index in range(len(y_edges) - 1)):
            return None

        header_row_count = 1 if has_header else 0
        matrix: List[List[Any]] = []
        if has_header:
            matrix.append(header_row)
        matrix.extend([[None] * len(columns) for _ in row_lines])

        merged_cells: List[Tuple[int, int, int]] = []
        prefix_cells: List[Tuple[int, str]] = []
        data_row_starts = row_starts

        # Assign whole PyMuPDF text blocks so wrapped lines remain one cell and
        # blocks spanning several data rows become vertical merged cells.
        for block in text_blocks:
            body_block_lines = [
                line for line in block.lines
                if line.center_y >= body_top - 2.0
                and line.center_y <= body_bottom + 25.0
                and line.key not in header_keys
            ]
            if not body_block_lines:
                continue

            block_top = min(line.y0 for line in body_block_lines)
            block_bottom = max(line.y1 for line in body_block_lines)
            if block_bottom < body_top - 3.0 or block_top > body_bottom + 25.0:
                continue

            col = self._column_for_span(block.x0, block.x1, x_edges)
            text_value = "\n".join(line.text.strip() for line in body_block_lines if line.text.strip())
            if not text_value:
                continue

            # A block belongs to every data row whose start lies inside its
            # vertical extent. This handles genuine vertically merged cells.
            target_rows = [
                index for index, row_top in enumerate(data_row_starts)
                if block_top - 1.0 <= row_top < block_bottom - 0.5
            ]
            if target_rows:
                first_row = target_rows[0]
                last_row = target_rows[-1]
                matrix_row = header_row_count + first_row
                existing = matrix[matrix_row][col]
                matrix[matrix_row][col] = self._combine_cell_text(existing, text_value)
                if last_row > first_row:
                    merged_cells.append((first_row, last_row, col))
                continue

            # A standalone label immediately before a data row is a row-group
            # label. Associate it with the next row rather than dropping it.
            next_rows = [index for index, row_top in enumerate(data_row_starts) if row_top >= block_bottom]
            if next_rows:
                next_row = next_rows[0]
                gap = data_row_starts[next_row] - block_bottom
                if gap <= 4.0 and col == 0:
                    prefix_cells.append((next_row, text_value))
                    continue

            # A line fragment that does not overlap a row start may still be a
            # continuation in the nearest data row. Only attach when vertically
            # close enough to avoid absorbing neighbouring paragraphs.
            nearest_row = min(
                range(len(data_row_starts)),
                key=lambda index: abs(row_centers[index] - (block_top + block_bottom) / 2.0),
            )
            if abs(row_centers[nearest_row] - (block_top + block_bottom) / 2.0) <= 7.0:
                matrix[header_row_count + nearest_row][col] = self._combine_cell_text(
                    matrix[header_row_count + nearest_row][col], text_value
                )

        # Group labels such as "die erste und zweite Halbwaise" apply to the
        # immediately following alternatives. Continue the prefix only while
        # the following rows share the same first word (e.g. "wenn ...").
        for target_row, prefix in prefix_cells:
            target_col = 0
            first_value = matrix[header_row_count + target_row][target_col]
            first_token = self._first_token(first_value)
            stop_at = target_row + 1
            while stop_at < len(row_lines):
                next_value = matrix[header_row_count + stop_at][target_col]
                if first_token and self._first_token(next_value) == first_token:
                    stop_at += 1
                else:
                    break
            for row_index in range(target_row, stop_at):
                data_index = header_row_count + row_index
                current = matrix[data_index][target_col]
                matrix[data_index][target_col] = self._combine_cell_text(prefix, current)

        # Count populated cells for candidate ranking only. Acceptance is left
        # entirely to the shared TableProcessor validation used by both methods.
        nonempty_cells = sum(
            1 for row in matrix for value in row
            if value is not None and str(value).strip()
        )

        # Build a regular logical grid. Vertically merged blocks get one bbox
        # spanning their covered rows; TableProcessor expands them in the same
        # way as merged cells detected by the line-based parser.
        merged_lookup: Dict[Tuple[int, int], int] = {}
        for first_row, last_row, col in merged_cells:
            matrix_first = header_row_count + first_row
            matrix_last = header_row_count + last_row
            merged_lookup[(matrix_first, col)] = matrix_last

        raw_cells: List[List[float]] = []
        for row_index in range(len(matrix)):
            for col_index in range(len(columns)):
                if any(
                    header_row_count + first_row <= row_index <= header_row_count + last_row
                    and merged_col == col_index
                    and row_index != header_row_count + first_row
                    for first_row, last_row, merged_col in merged_cells
                ):
                    continue

                if row_index in range(header_row_count, len(matrix)) and (row_index, col_index) in merged_lookup:
                    last_matrix_row = merged_lookup[(row_index, col_index)]
                    y0 = y_edges[row_index]
                    y1 = y_edges[last_matrix_row + 1]
                else:
                    y0 = y_edges[row_index]
                    y1 = y_edges[row_index + 1]

                raw_cells.append([x_edges[col_index], y0, x_edges[col_index + 1], y1])

        bbox = (x_edges[0], y_edges[0], x_edges[-1], y_edges[-1])
        raw_table = {
            "table_number": None,
            "page_number": None,
            "bbox": list(bbox),
            "row_count": len(matrix),
            "column_count": len(columns),
            "cells": raw_cells,
            "extracted_data": matrix,
            "detection_method": "text_position",
        }

        score = float(len(row_lines) * len(columns) + nonempty_cells)
        return _TableCandidate(
            raw_table=raw_table,
            bbox=bbox,
            row_count=len(matrix),
            column_count=len(columns),
            score=score,
        )

    @classmethod
    def _is_numeric_cell(cls, value: str) -> bool:
        cleaned = re.sub(r"\s+", " ", str(value).strip())
        if not cleaned or cls._DATE_RE.fullmatch(cleaned):
            return False
        return bool(cls._NUMBER_RE.fullmatch(cleaned))

    @classmethod
    def _looks_like_date_or_period(cls, value: str) -> bool:
        text = str(value).strip().lower()
        return bool(
            cls._DATE_RE.search(text)
            or text.startswith(("bis ", "vom ", "ab ", "from ", "until "))
        )

    @staticmethod
    def _combine_cell_text(existing: Any, value: str) -> str:
        if existing is None or not str(existing).strip():
            return value
        if value in str(existing).split("\n"):
            return str(existing)
        return f"{existing}\n{value}"

    @staticmethod
    def _first_token(value: Any) -> str:
        if value is None:
            return ""
        match = re.search(r"[\wÄÖÜäöüß]+", str(value).strip(), flags=re.UNICODE)
        return match.group(0).lower() if match else ""

    @staticmethod
    def _overlap_ratio(
        first: Tuple[float, float, float, float],
        second: Tuple[float, float, float, float],
    ) -> float:
        x0 = max(first[0], second[0])
        y0 = max(first[1], second[1])
        x1 = min(first[2], second[2])
        y1 = min(first[3], second[3])
        if x1 <= x0 or y1 <= y0:
            return 0.0
        intersection = (x1 - x0) * (y1 - y0)
        area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        smaller = min(area_first, area_second)
        return intersection / smaller if smaller > 0 else 0.0
