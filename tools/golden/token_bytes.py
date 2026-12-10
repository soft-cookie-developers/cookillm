"""The bytes llama.cpp writes for each token of a byte-level BPE vocabulary, read from a GGUF
checkpoint with the gguf-py of a llama.cpp checkout, and llama-server's test for a character cut
off at the end of its text.

llama-server reports a generated token's probabilities only once the text it has generated ends
on a whole UTF-8 character (process_token, validate_utf8 in tools/server). A character that the
model writes as two or more tokens leaves the probabilities of every token but its last out of
/completion's completion_probabilities. readings() finds which tokens those are, so a recording
can mark them as having no reading instead of shifting the later ones.
"""

import sys
from pathlib import Path

# gguf-py's token types (gguf.TokenType).
NORMAL = 1
USER_DEFINED = 4


def byte_decoder():
    """GPT-2's map from the printable characters a byte-level BPE vocabulary stores back to bytes
    (llama_decode_text in llama-vocab.cpp)."""
    printable = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
                 + list(range(ord("®"), ord("ÿ") + 1)))
    codes = printable[:]
    shift = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codes.append(256 + shift)
            shift += 1
    return {chr(code): byte for byte, code in zip(printable, codes)}


class TokenBytes:
    """Each token's bytes as llama-server writes them, with special tokens left out."""

    def __init__(self, llama_cpp_dir, gguf_path):
        sys.path.insert(0, str(Path(llama_cpp_dir) / "gguf-py"))
        import gguf  # pylint: disable=import-outside-toplevel

        reader = gguf.GGUFReader(gguf_path)
        if self._string(reader, "tokenizer.ggml.model") != "gpt2":
            raise ValueError(f"{gguf_path}: not a byte-level BPE vocabulary")
        tokens = reader.fields["tokenizer.ggml.tokens"]
        types = reader.fields["tokenizer.ggml.token_type"]
        decoder = byte_decoder()
        self.pieces = []
        for index, data_index in enumerate(tokens.data):
            text = bytes(tokens.parts[data_index]).decode("utf-8")
            kind = int(types.parts[types.data[index]][0])
            if kind == NORMAL:
                self.pieces.append(bytes(decoder[c] for c in text))
            elif kind == USER_DEFINED:
                self.pieces.append(text.encode("utf-8"))
            else:
                self.pieces.append(b"")

    @staticmethod
    def _string(reader, key):
        field = reader.fields[key]
        return bytes(field.parts[field.data[0]]).decode("utf-8")

    def readings(self, ids):
        """For each token, whether llama-server reports its probabilities: whether the text ends
        on a whole character once the token is written."""
        text = b""
        found = []
        for token in ids:
            text += self.pieces[token]
            found.append(cut_off_at(text) == len(text))
        return found, text


def cut_off_at(text):
    """llama-server's validate_utf8: the length of `text` without a multi-byte character cut off at
    its end."""
    length = len(text)
    for back in range(1, min(4, length) + 1):
        byte = text[length - back]
        if (byte & 0xE0) == 0xC0 and back < 2:
            return length - back
        if (byte & 0xF0) == 0xE0 and back < 3:
            return length - back
        if (byte & 0xF8) == 0xF0 and back < 4:
            return length - back
    return length
