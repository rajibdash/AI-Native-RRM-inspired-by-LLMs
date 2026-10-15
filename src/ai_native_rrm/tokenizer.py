from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

PAD, BOS, EOS, UNK = "<PAD>", "<BOS>", "<EOS>", "<UNK>"
TASKS = ("PDCCH", "PDSCH", "PUSCH", "PUCCH")


def integer_tokens(value: int) -> list[str]:
    if not isinstance(value, int) or isinstance(value, bool) or abs(value) > 999_999_999:
        raise ValueError("integer is outside the supported range [-999999999, 999999999]")
    result = ["INT", "NEG" if value < 0 else "POS"]
    magnitude = abs(value)
    while True:
        result.append(f"D{magnitude % 100:02d}")
        magnitude //= 100
        if magnitude == 0:
            break
    return result + ["ENDNUM"]


def float_tokens(value: float | int | Decimal) -> list[str]:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("float must be finite and representable") from None
    if not number.is_finite():
        raise ValueError("float must be finite")
    rounded = number.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
    if abs(rounded) >= Decimal("1000000"):
        raise ValueError("float integer component must be less than 1000000")
    negative = rounded.is_signed()
    whole, fraction = f"{abs(rounded):.6f}".split(".")
    chunks = [f"D{int(whole[i:i + 2]):02d}" for i in range(len(whole) - 2, -1, -2)]
    if len(whole) % 2:
        chunks.append(f"D{int(whole[0]):02d}")
    groups = [fraction[i:i + 2] for i in range(0, 6, 2)]
    return ["FLOAT", "NEG" if negative else "POS", *chunks, "DOT",
            *(f"D{int(group):02d}" for group in groups), "ENDFLT"]


def integer_from_tokens(tokens: list[str] | tuple[str, ...]) -> int:
    if len(tokens) < 4 or tokens[:1] != ["INT"] or tokens[1] not in {"NEG", "POS"} \
            or tokens[-1] != "ENDNUM":
        raise ValueError("invalid integer token sequence")
    chunks = tokens[2:-1]
    if not chunks or any(not token.startswith("D") or not token[1:].isdigit()
                         or not 0 <= int(token[1:]) <= 99 for token in chunks):
        raise ValueError("invalid integer digit chunk")
    value = sum(int(token[1:]) * 100**index for index, token in enumerate(chunks))
    if value > 999_999_999:
        raise ValueError("integer token sequence exceeds supported range")
    return -value if tokens[1] == "NEG" else value


def float_from_tokens(tokens: list[str] | tuple[str, ...]) -> Decimal:
    if len(tokens) < 8 or tokens[:1] != ["FLOAT"] or tokens[1] not in {"NEG", "POS"} \
            or tokens[-1] != "ENDFLT" or "DOT" not in tokens:
        raise ValueError("invalid float token sequence")
    dot = tokens.index("DOT")
    integer = integer_from_tokens(["INT", "POS", *tokens[2:dot], "ENDNUM"])
    groups = tokens[dot + 1:-1]
    if len(groups) != 3 or any(not token.startswith("D") or not token[1:].isdigit()
                               or not 0 <= int(token[1:]) <= 99 for token in groups):
        raise ValueError("float requires three two-digit fractional groups")
    fraction = "".join(token[1:] for token in groups)
    value = Decimal(f"{integer}.{fraction}")
    return -value if tokens[1] == "NEG" else value


def offset_tokens(value: int, current_slot: int) -> list[str]:
    if not isinstance(value, int) or not isinstance(current_slot, int):
        raise ValueError("slot offsets require integer slot indices")
    return ["OFFSET", *integer_tokens(value - current_slot)]


class Vocabulary:
    """Fixed vocabulary: model construction and inference always share identical IDs."""

    def __init__(self) -> None:
        tokens = [PAD, BOS, EOS, UNK, "INT", "FLOAT", "POS", "NEG", "DOT", "ENDNUM", "ENDFLT",
                  "REC:IC", "REC:OBS", "REC:HISTORY", "OFFSET", "FDD", "TDD", "DL", "UL", "BOTH",
                  "PENDING", "CLEAR", "NOOP", *TASKS]
        tokens += [f"K:{key}" for key in (
            "slot", "duplex", "dl_prbs", "ul_prbs", "cce_count", "ue", "priority", "cqi",
            "phr_db", "dl_bytes", "ul_bytes", "pending_pucch", "pdcch", "pdsch", "pusch", "pucch",
            "aggregation", "start_cce", "start_prb", "prb_count", "mcs", "symbols",
        )]
        tokens += [f"D{i:02d}" for i in range(100)]
        tokens += [f"UE{i}" for i in range(8)]
        tokens += [f"AGG{i}" for i in (1, 2, 4, 8, 16)]
        tokens += [f"CCE{i}" for i in range(64)]
        tokens += [f"PRB{i}" for i in range(128)]
        tokens += [f"LEN{i}" for i in range(1, 129)]
        tokens += [f"MCS{i}" for i in range(16)]
        tokens += [f"SYM{i}" for i in range(1, 15)]
        self.tokens = tuple(dict.fromkeys(tokens))
        self.ids = {token: index for index, token in enumerate(self.tokens)}

    def encode(self, tokens: list[str] | tuple[str, ...]) -> list[int]:
        return [self.ids.get(token, self.ids[UNK]) for token in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.tokens[index] if 0 <= index < len(self.tokens) else UNK for index in ids]

    def state_dict(self) -> list[str]:
        return list(self.tokens)

    @classmethod
    def from_state_dict(cls, tokens: list[str]) -> "Vocabulary":
        vocabulary = cls()
        if tokens != list(vocabulary.tokens):
            raise ValueError("checkpoint vocabulary does not match this tokenizer version")
        return vocabulary
