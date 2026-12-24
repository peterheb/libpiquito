"""A SentencePiece model file read with the protobuf wire format alone, and
its decoder.

Only the decode direction matters here: the engine turns token ids into
text and never text into ids. That needs each piece's string and type and
three settings, from sentencepiece_model.proto:

    ModelProto        pieces = 1, trainer_spec = 2, normalizer_spec = 3
    SentencePiece     piece = 1, score = 2, type = 3
    TrainerSpec       model_type = 3, vocab_size = 4, byte_fallback = 35,
                      unk_surface = 44
    NormalizerSpec    add_dummy_prefix = 3, remove_extra_whitespaces = 4

decode() is sentencepiece's DecodeIds as its C++ spells it, written out so
that the C detokenizer (core/tokens.c) has a definition to be held to.
"""

from .onnxpb import fields

NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
TYPE_NAMES = {
    NORMAL: "normal",
    UNKNOWN: "unknown",
    CONTROL: "control",
    USER_DEFINED: "user",
    UNUSED: "unused",
    BYTE: "byte",
}
SPACE = "▁"  # the piece's spelling of a space


def _decode_utf8(buf):
    """SentencePiece's string_util::DecodeUTF8 over a run of BYTE pieces:
    each well-formed UTF-8 codepoint consumes its 1..4 bytes; any ill-formed
    byte consumes 1 byte and emits U+FFFD."""
    out, i, n = [], 0, len(buf)
    while i < n:
        b0 = buf[i]
        if b0 < 0x80:
            out.append(chr(b0))
            i += 1
            continue
        if 0xC2 <= b0 <= 0xDF:
            k, cp, lo = 2, b0 & 0x1F, 0x80
        elif 0xE0 <= b0 <= 0xEF:
            k, cp, lo = 3, b0 & 0x0F, 0x800
        elif 0xF0 <= b0 <= 0xF4:
            k, cp, lo = 4, b0 & 0x07, 0x10000
        else:
            out.append("\ufffd")
            i += 1
            continue
        if i + k <= n and all((buf[i + j] & 0xC0) == 0x80 for j in range(1, k)):
            for j in range(1, k):
                cp = (cp << 6) | (buf[i + j] & 0x3F)
            if lo <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):
                out.append(chr(cp))
                i += k
                continue
        out.append("\ufffd")
        i += 1
    return "".join(out)


class Model:
    def __init__(self, data):
        self.pieces, self.types = [], []
        self.model_type, self.byte_fallback = 1, False
        self.unk_surface = " ⁇ "
        self.add_dummy_prefix, self.remove_extra_whitespaces = True, True
        for f, wt, v in fields(data):
            if f == 1 and wt == 2:
                piece, typ = "", NORMAL
                for ff, wwt, vv in fields(v):
                    if ff == 1 and wwt == 2:
                        piece = bytes(vv).decode("utf-8")
                    elif ff == 3 and wwt == 0:
                        typ = vv
                if typ not in TYPE_NAMES:
                    raise ValueError(
                        "piece %d has unknown type %d" % (len(self.pieces), typ)
                    )
                self.pieces.append(piece)
                self.types.append(typ)
            elif f == 2 and wt == 2:
                for ff, wwt, vv in fields(v):
                    if ff == 3 and wwt == 0:
                        self.model_type = vv
                    elif ff == 35 and wwt == 0:
                        self.byte_fallback = bool(vv)
                    elif ff == 44 and wwt == 2:
                        self.unk_surface = bytes(vv).decode("utf-8")
            elif f == 3 and wt == 2:
                for ff, wwt, vv in fields(v):
                    if ff == 3 and wwt == 0:
                        self.add_dummy_prefix = bool(vv)
                    elif ff == 4 and wwt == 0:
                        self.remove_extra_whitespaces = bool(vv)
        if not self.pieces:
            raise ValueError("no pieces: not a SentencePiece model")

    def decode(self, ids):
        """sentencepiece's Decode (sentencepiece_processor.cc): a control
        piece is nothing, the unknown piece is unk_surface, a run of byte
        pieces (<0xNN>, or a 1-byte bytes entry from a .pkf) is decoded as
        UTF-8 with U+FFFD per ill-formed byte, and any other piece is its
        text with its space symbols made spaces. While nothing has been
        written and no leading space consumed, a piece's leading space symbol
        is consumed, when the model adds a dummy prefix or removes extra
        whitespace; removing extra whitespace keeps consuming them until text
        appears."""
        out, buf, seen = [], bytearray(), False
        for i in ids:
            typ, piece = self.types[i], self.pieces[i]
            if typ == BYTE:
                b = (
                    piece[0]
                    if isinstance(piece, (bytes, bytearray))
                    else int(piece[3:5], 16)
                )
                buf.append(b)
                seen = False
                continue
            if buf:
                out.append(_decode_utf8(buf))
                buf.clear()
            bos_ws = not seen and not out
            seen = False
            if typ == CONTROL:
                continue
            if typ == UNKNOWN:
                s = self.unk_surface
            else:
                if (
                    bos_ws
                    and (self.add_dummy_prefix or self.remove_extra_whitespaces)
                    and piece.startswith(SPACE)
                ):
                    piece = piece[1:]
                    seen = not self.remove_extra_whitespaces
                s = piece.replace(SPACE, " ")
            if s:
                out.append(s)
        if buf:
            out.append(_decode_utf8(buf))
        return "".join(out)
