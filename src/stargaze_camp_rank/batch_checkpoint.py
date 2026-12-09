"""Top-level alias for the batch checkpoint / session governance store."""

from stargaze_camp_rank.batch_recommend.checkpoint_store import BatchGovernanceStore

BatchCheckpointStore = BatchGovernanceStore

__all__ = ["BatchGovernanceStore", "BatchCheckpointStore"]
