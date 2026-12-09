"""Eager, rank-local refill of selected KV rows into engine-owned slots."""

from .refill import SparseRefill, snapshot_plan

__all__ = ["SparseRefill", "snapshot_plan"]
