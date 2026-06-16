"""Dimension Annotation Tool - Revision memory JSON persistence.

Provides CRUD operations on revision_memory.json for storing learned
annotation rules per product subcategory.
"""

import json
import os
import tempfile
from pathlib import Path

MEMORY_FILE = Path("revision_memory.json")


class RevisionMemory:
    """Manages revision rules persisted in a JSON file.

    Rules are stored as a dict mapping subcategory paths to lists of
    rule strings. File I/O is wrapped in try/except for corruption
    recovery, and writes are atomic (write to temp file, then rename).
    """

    def __init__(self, filepath: Path = MEMORY_FILE):
        self.filepath = filepath
        self._data: dict[str, list[str]] = self._load()

    def _load(self) -> dict[str, list[str]]:
        """Load memory from JSON file. Returns empty dict if file missing or corrupt."""
        try:
            if not self.filepath.exists():
                return {}
            text = self.filepath.read_text(encoding="utf-8")
            data = json.loads(text)
            if not isinstance(data, dict):
                return {}
            # Validate structure: keys should be strings, values should be lists of strings
            result: dict[str, list[str]] = {}
            for key, value in data.items():
                if isinstance(key, str) and isinstance(value, list):
                    result[key] = [item for item in value if isinstance(item, str)]
            return result
        except (json.JSONDecodeError, OSError, ValueError):
            # Corruption recovery: return empty dict
            return {}

    def save(self) -> None:
        """Write current state to JSON file atomically.

        Writes to a temporary file in the same directory, then renames
        to the target path. This prevents corruption from interrupted writes.
        """
        try:
            # Ensure parent directory exists
            self.filepath.parent.mkdir(parents=True, exist_ok=True)

            # Write to temp file in same directory, then rename for atomicity
            dir_path = self.filepath.parent
            fd, tmp_path = tempfile.mkstemp(
                suffix=".tmp",
                prefix=".revision_memory_",
                dir=str(dir_path),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(self._data, f, indent=2, ensure_ascii=False)
                # Atomic rename
                os.replace(tmp_path, str(self.filepath))
            except Exception:
                # Clean up temp file on failure
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except OSError:
            # If we can't write, silently fail but keep in-memory state
            pass

    def get_rules(self, subcategory_path: str) -> list[str]:
        """Get revision rules for a subcategory. Returns empty list if none."""
        return list(self._data.get(subcategory_path, []))

    def add_rule(self, subcategory_path: str, rule: str) -> None:
        """Append a rule for the given subcategory and persist."""
        if subcategory_path not in self._data:
            self._data[subcategory_path] = []
        self._data[subcategory_path].append(rule)
        self.save()

    def clear_category(self, subcategory_path: str) -> None:
        """Remove all rules for a specific subcategory."""
        if subcategory_path in self._data:
            del self._data[subcategory_path]
            self.save()

    def clear_all(self) -> None:
        """Remove all revision memory."""
        self._data = {}
        self.save()
