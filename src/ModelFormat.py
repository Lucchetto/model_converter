import json
import os
import struct
import zipfile
from enum import StrEnum

# A safetensors JSON header is normally a few hundred KB at most; anything beyond this is not a header.
MAX_HEADER_BYTES = 10 * 1024 * 1024


class InputModelFormat(StrEnum):
    TORCH = "torch"
    SAFETENSORS = "safetensors"

    @classmethod
    def from_value(cls, value):
        """Get the enum constant for the given value, or None if the value doesn't exist."""
        return cls(value) if value in cls._value2member_map_ else None

    @property
    def extension(self) -> str:
        """Extension spandrel uses to select the loader for this format."""
        if self is InputModelFormat.SAFETENSORS:
            return ".safetensors"
        return ".pth"


def _has_torch_archive(path: str) -> bool:
    """A torch.save() zip archive always contains a data.pkl entry."""
    try:
        with zipfile.ZipFile(path) as archive:
            return any(
                name == "data.pkl" or name.endswith("/data.pkl")
                for name in archive.namelist()
            )
    except zipfile.BadZipFile:
        return False


def _is_safetensors_header(header) -> bool:
    if not isinstance(header, dict):
        return False
    if "__metadata__" in header:
        return True
    return any(
        isinstance(value, dict) and "data_offsets" in value
        for value in header.values()
    )


def detect_model_format(path: str) -> InputModelFormat | None:
    """Detect the model container by its contents, or None if it is not a known format.

    The file extension cannot be trusted: uploads often arrive without one (or
    with the wrong one), and spandrel picks its loader from the extension of the
    path it is handed. This only reads the first few bytes and never imports torch.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        head = handle.read(9)

    # torch.save() writes a zip archive by default; legacy checkpoints are a bare
    # pickle stream starting with a PROTO opcode (0x80).
    if head[:2] == b"PK":
        return InputModelFormat.TORCH if _has_torch_archive(path) else None
    if head[:1] == b"\x80":
        return InputModelFormat.TORCH

    # safetensors: little-endian u64 header length, followed by that many bytes of JSON.
    if len(head) >= 9:
        header_length = struct.unpack("<Q", head[:8])[0]
        if 8 < header_length and 8 + header_length <= size and header_length <= MAX_HEADER_BYTES:
            with open(path, "rb") as handle:
                handle.seek(8)
                try:
                    header = json.loads(handle.read(header_length))
                except ValueError:
                    return None
            if _is_safetensors_header(header):
                return InputModelFormat.SAFETENSORS

    return None
