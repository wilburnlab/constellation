"""A fragment's own shadow shifts for the ladder tests, from the independent
own-isotope oracle (``_own_isotope_oracle_f13e``, numpy and math only, no
production code). Since §1.3 a shadow position on the ion's own isotopes
(each above 10⁻⁶ of its apex, within the shadow tolerance) is neither a hit
nor exposed (``shadows.own_positions``; ladder-evidence plan §1.3, decisions
20, 26, 31): the ladder's oracles leave those shifts out as production does.

For an unlabelled fragment only positive shifts can be its own (it has no
lighter forms), so a test that wants a chance hit places it at a negative
shift.
"""

from __future__ import annotations

import functools

import _own_isotope_oracle_f13e as F

#: ``IonType`` codes of the ladder's ions.
_NAMES = {1: "b", 4: "y"}


@functools.lru_cache(maxsize=None)
def own_shifts(seq: str, ion_type: int, number: int, frag_z: int, channel_mz: float,
               floor: float = 1e-6) -> frozenset:  # fmt: skip
    """The shifts k (of the pilot's 40) at which the shadow position of the
    monoisotopic channel at ``channel_mz`` of ``seq``'s b or y ion
    ``number`` at ``frag_z`` lands on one of its own isotopes, under the
    envelope isolation (a fragment's natural envelope; one isotope channel
    placed, its M+0)."""
    ion = F.fragment(seq, _NAMES[int(ion_type)], int(number))
    comps = F.components(ion)
    m0mz = (F.mono_mass(ion) + int(frag_z) * F.PROTON) / int(frag_z)
    return frozenset(F.own_shifts(comps, m0mz, int(frag_z), float(channel_mz), 0, 0, 0, floor=floor,
                                  rule="summed"))  # fmt: skip
