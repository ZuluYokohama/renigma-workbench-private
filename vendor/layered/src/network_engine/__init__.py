"""network_engine: turns measurement streams into a living network of relations.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from .errors import (InvariantError, UnitError, RangeError, FiniteError, TimeAxisError,
                     ManifoldError, CausalOrderError, ClockError, SchemaError)
from .units import Unit, parse, ONE, SECOND
from .manifold import Manifold, EUCLIDEAN, UNIT_QUATERNION, qmul, qconj, qexp_rotvec, qrotate, qangle, quat_from_matrix
from .channel import ChannelSpec
from .stream import Stream, ClockRelation, PLANCK_TIME_S
from .maps import DerivedMap, combine, product_map, quotient_map, sum_map, norm_map
from .index import SelectedIndex, Span
from .order import CausalOrder, Event
from .relations import RelationGraph, RelationBlock
from .intervals import (EventSet, IntervalMatrix, EventGraph, sample_events, crossing_events, change_events,
                        saturation_events, interval_matrix, next_k_matrix, isi_stats, to_ticks, DEFAULT_TICK_S)
from .linegraph import RelationNodes, from_edges, from_relation_graph, from_event_graph, iterate, repeat, level_stats
from .dynamics import DynamicLinearRelation, windows, regime_changes, count_scaling, snapshot_series

__version__ = "0.2.0"

from .weights import screen, physical_weights, observed_weights, stream_weights, relation_node_weights
from .multiscale import haar_variance, haar_exponent, variance_scale_series, variance_scale_network, couple
