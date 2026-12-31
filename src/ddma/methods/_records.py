"""Shared bookkeeping of the transitions a learnt model has seen (CR-11, data that keeps
arriving): the models whose maps only shrink with more data record the fingerprints of
their data, so :func:`ddma.core.after_update` can tell whether a result built on them
survives a new data set."""

from __future__ import annotations

import numpy as np

__all__ = ["RecordsData"]


class RecordsData:
    """Mixin for models fitted on rows ``(z, r)`` whose bounds only shrink with more data.

    The fingerprints of the rows ``[z, r]`` are kept as a set (a model that learns a row
    twice learns nothing new). They match the fingerprints of transitions
    (:func:`ddma.core.row_fingerprints`) when ``z`` is the state and input and ``r`` the
    successor, in this order. For a model of part of each transition, set
    :attr:`data_columns` to the columns of the transition row (state, input, successor
    concatenated) that ``[z, r]`` are, for example ``(0, 1, 2, 4)`` for the second successor
    coordinate of a system with two states and one input as a function of the state and
    input.
    """

    #: response of the recorded data (a key of :func:`ddma.core.data_responses`)
    data_response = "tightens"
    #: which columns of a transition row the rows ``[z, r]`` are (None: the whole row)
    data_columns = None
    _seen = None  # sorted unique fingerprints of the rows learnt (None: not recorded)

    def _record_rows(self, Z, R) -> None:
        """Add the fingerprints of the rows ``[Z, R]`` just learnt."""
        from ..core.bound.updates import fingerprint_rows

        Z = np.atleast_2d(np.asarray(Z, float))
        R = np.asarray(R, float)
        if len(Z) == 0 or R.size == 0:
            fp = np.zeros(0, np.uint64)
        else:
            fp = np.unique(fingerprint_rows(np.hstack([Z, R.reshape(len(Z), -1)])))
        seen = self._seen
        self._seen = fp if seen is None else np.union1d(seen, fp)

    def _merge_records(self, *others) -> None:
        """Set the record to the union of the records of ``others``; None (not recorded) if
        any has none or their :attr:`data_columns` differ (their fingerprints hash
        different columns)."""
        seen = [o._seen for o in others]
        cols = {o.data_columns if o.data_columns is None else tuple(o.data_columns) for o in others}
        if any(s is None for s in seen) or len(cols) > 1:
            self._seen = None
        else:
            self._seen = np.unique(np.concatenate(seen))

    @property
    def data_basis(self):
        """The rows the model has learnt (:class:`ddma.core.DataBasis`, CR-11), with
        response :attr:`data_response` (``"tightens"``: more data only shrink the map, so a
        result proven with this model holds for the model after any update; TAC 2024,
        Prop. 3, for the simulating maps; thesis Ch. 3, Props. 11 and 13, and ADHS 2024,
        eqs. (7)-(10), for the growth cones). Read by the model's guarantee and by
        :func:`ddma.core.after_update`. None when the model has not recorded its data (one
        built directly from bounds, or pickled before ddma recorded them): its results
        are then recomputed after new data."""
        from ..core.bound.updates import DataBasis

        seen = self._seen
        if seen is None:
            return None
        return DataBasis(seen, self.data_response, columns=self.data_columns)
