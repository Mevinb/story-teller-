"""Memory components, loaded only when requested.

Structured project storage also runs inside the standalone MCP server, where
loading embeddings and inference providers would add unnecessary dependencies.
"""
from importlib import import_module

__all__ = [
    "StateManager",
    "VectorStore",
    "Retriever",
    "EvolutionEngine",
    "evolve_after_scene",
    "RelationshipGraph",
    "ArcTracker",
    "EventExtractor",
    "ImportanceRanker",
    "MemoryCompressor",
    "TensionTracker",
    "MotifTracker",
]

_MODULES = {
    "StateManager": "state_manager", "VectorStore": "vector_store", "Retriever": "retriever",
    "EvolutionEngine": "evolution_engine", "evolve_after_scene": "evolution_engine",
    "RelationshipGraph": "relationship_graph", "ArcTracker": "arc_tracker",
    "EventExtractor": "event_extractor", "ImportanceRanker": "importance_ranker",
    "MemoryCompressor": "memory_compressor", "TensionTracker": "tension_tracker",
    "MotifTracker": "motif_tracker",
}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_MODULES[name]}", __name__), name)
    globals()[name] = value
    return value

