"""Plugin: registers the SYNTHETIC example maps from network_engine.examples.nine_axis_synthetic.
Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from network_engine.kernel import register_map
from network_engine.examples import nine_axis_synthetic as EX2

register_map("complementary_fusion", EX2.FUSE)
register_map("gyro_only", EX2.GYRO_ONLY)
register_map("reference_only", EX2.REF_ONLY)
