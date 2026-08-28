"""Dependency-free UTF-8 byte tokenizer with four chat control tokens.

IDs 0..255 are raw UTF-8 bytes.
256 = <BOS>, 257 = <EOS>, 258 = <|user|>, 259 = <|assistant|>.
"""

BOS = 256
EOS = 257
USER = 258
ASSISTANT = 259
VOCAB_SIZE = 260

SPECIAL_TO_ID = {
    "<|bos|>": BOS,
    "<|eos|>": EOS,
    "<|user|>": USER,
    "<|assistant|>": ASSISTANT,
}
ID_TO_SPECIAL = {v: k for k, v in SPECIAL_TO_ID.items()}


def encode(text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
    """Encode UTF-8 text while recognizing Aura's chat control markers."""
    ids: list[int] = []
    if add_bos:
        ids.append(BOS)

    i = 0
    markers = sorted(SPECIAL_TO_ID, key=len, reverse=True)
    while i < len(text):
        found = None
        for marker in markers:
            if text.startswith(marker, i):
                found = marker
                break
        if found is not None:
            ids.append(SPECIAL_TO_ID[found])
            i += len(found)
        else:
            j = i + 1
            while j < len(text) and not any(text.startswith(m, j) for m in markers):
                j += 1
            ids.extend(text[i:j].encode("utf-8"))
            i = j

    if add_eos:
        ids.append(EOS)
    return ids


def decode(ids: list[int]) -> str:
    """Decode token IDs back to text, preserving special chat markers."""
    chunks: list[str] = []
    byte_buffer = bytearray()

    def flush_bytes():
        if byte_buffer:
            chunks.append(bytes(byte_buffer).decode("utf-8", errors="replace"))
            byte_buffer.clear()

    for token_id in ids:
        if 0 <= token_id <= 255:
            byte_buffer.append(token_id)
        elif token_id in ID_TO_SPECIAL:
            flush_bytes()
            chunks.append(ID_TO_SPECIAL[token_id])

    flush_bytes()
    return "".join(chunks)
