"""Dataset interface helper for FlashDrive inference scripts.

(The 16-frame → 4-frame streaming-window converter lives with the rest of the
streaming code in :mod:`flashdrive.streaming`.)
"""


def create_avdi(cache_dir=None):
    """Create a PhysicalAIAVDatasetInterface."""
    import physical_ai_av

    return physical_ai_av.PhysicalAIAVDatasetInterface(cache_dir=cache_dir)
