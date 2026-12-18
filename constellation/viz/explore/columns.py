"""How a column is held, and the string operations on it (§3.3.2).

A string column is dictionary-encoded when its dictionary is at most a
quarter of its length, and evaluated at the dictionary level: PyArrow 22
has no ``match_substring`` / ``starts_with`` kernel for a dictionary array
and its multi-key table sort refuses one, so

- equality and ``in`` compare indices with the values' positions in the
  dictionary;
- substring and prefix are matched in the dictionary, then ``is_in`` on the
  indices;
- a sort goes through a rank key: the dictionary ranked, each index mapped
  to its value's rank (null where the value is null).

Every function here takes a single array (one chunk) and returns a boolean
array **without nulls**: a null value matches nothing (the truth table's
null rule, §3.4, applied by the caller as ``is null``).
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

#: A string column is encoded when its distinct values are at most this
#: share of its length.
ENCODE_SHARE = 0.25


def single(column: pa.Array | pa.ChunkedArray) -> pa.Array:
    """One array (chunks combined, dictionaries unified)."""
    if isinstance(column, pa.ChunkedArray):
        if column.num_chunks == 1:
            return column.chunk(0)
        if pa.types.is_dictionary(column.type):
            column = column.unify_dictionaries()
        return column.combine_chunks()
    return column


def is_string(typ: pa.DataType) -> bool:
    return pa.types.is_string(typ) or pa.types.is_large_string(typ)


def is_dictionary(arr) -> bool:
    return pa.types.is_dictionary(arr.type)


def encode(column: pa.Array | pa.ChunkedArray, *, share: float = ENCODE_SHARE) -> pa.Array:
    """The column as Explore holds it: a string column dictionary-encoded
    (int32 indices) when it has at most ``share`` of its length in distinct
    values, anything else as it is, one chunk either way."""
    arr = single(column)
    if is_dictionary(arr):
        arr = arr.dictionary_decode()
    if not is_string(arr.type) or len(arr) == 0:
        return arr
    encoded = pc.dictionary_encode(arr)
    if len(encoded.dictionary) > share * len(arr):
        return arr
    return encoded


def nbytes(arr) -> int:
    """Bytes held (buffers, a dictionary's included)."""
    return int(arr.nbytes) if not isinstance(arr, pa.ChunkedArray) else int(
        sum(c.nbytes for c in arr.chunks)
    )


def _filled(mask: pa.Array) -> pa.Array:
    return pc.fill_null(mask, False)


def _in_indices(arr: pa.DictionaryArray, positions: pa.Array) -> pa.Array:
    if len(positions) == 0:
        import numpy as np

        return pa.array(np.zeros(len(arr), np.bool_))
    return _filled(pc.is_in(arr.indices, value_set=positions.cast(arr.indices.type)))


def _dict_positions(dictionary: pa.Array, values) -> pa.Array:
    """Positions in ``dictionary`` of ``values`` (those it holds)."""
    mask = pc.is_in(dictionary, value_set=pa.array(list(values), dictionary.type))
    return pc.indices_nonzero(mask)


def equal(arr: pa.Array, value) -> pa.Array:
    if is_dictionary(arr):
        return _in_indices(arr, _dict_positions(arr.dictionary, [value]))
    return _filled(pc.equal(arr, pa.scalar(value, arr.type)))


def isin(arr: pa.Array, values) -> pa.Array:
    values = list(values)
    if is_dictionary(arr):
        return _in_indices(arr, _dict_positions(arr.dictionary, values))
    return _filled(pc.is_in(arr, value_set=pa.array(values, arr.type)))


def contains(arr: pa.Array, text: str) -> pa.Array:
    """Values holding ``text`` (byte-wise, case kept)."""
    if is_dictionary(arr):
        hit = pc.match_substring(arr.dictionary, text)
        return _in_indices(arr, pc.indices_nonzero(hit))
    return _filled(pc.match_substring(arr, text))


def startswith(arr: pa.Array, text: str) -> pa.Array:
    if is_dictionary(arr):
        hit = pc.starts_with(arr.dictionary, text)
        return _in_indices(arr, pc.indices_nonzero(hit))
    return _filled(pc.starts_with(arr, text))


def compare(arr: pa.Array, op: str, value) -> pa.Array:
    """``<`` ``<=`` ``>`` ``>=`` ``!=`` ``=`` against a scalar; a string
    order is byte-wise, as Arrow's. On a dictionary column an order compares
    in the dictionary and maps the result through the indices."""
    fn = {
        "=": pc.equal,
        "!=": pc.not_equal,
        "<": pc.less,
        "<=": pc.less_equal,
        ">": pc.greater,
        ">=": pc.greater_equal,
    }[op]
    if is_dictionary(arr):
        if op == "=":
            return equal(arr, value)
        hit = _filled(fn(arr.dictionary, pa.scalar(value, arr.dictionary.type)))
        out = _in_indices(arr, pc.indices_nonzero(hit))
        # a null value matches nothing, != included
        return pc.and_(out, pc.is_valid(arr))
    return _filled(fn(arr, pa.scalar(value, arr.type)))


def rank_key(arr: pa.Array) -> pa.Array:
    """A key that sorts as ``arr`` does: for a dictionary column each value's
    rank among the dictionary's (null where null); anything else as it is."""
    if not is_dictionary(arr):
        return arr
    order = pc.sort_indices(arr.dictionary)
    ranks = pa.array(
        _inverse(order.to_numpy(zero_copy_only=False)), pa.int32()
    )
    return pc.take(ranks, arr.indices)


def _inverse(order):
    import numpy as np

    inv = np.empty(order.size, np.int32)
    inv[order] = np.arange(order.size, dtype=np.int32)
    return inv


def plain(arr: pa.Array) -> pa.Array:
    """The values as a plain array."""
    return arr.dictionary_decode() if is_dictionary(arr) else arr


__all__ = [
    "ENCODE_SHARE",
    "compare",
    "contains",
    "encode",
    "equal",
    "is_dictionary",
    "is_string",
    "isin",
    "nbytes",
    "plain",
    "rank_key",
    "single",
    "startswith",
]
