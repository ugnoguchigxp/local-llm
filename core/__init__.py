"""Core primitives, imported lazily so decision services do not load chat dependencies."""

__all__ = ["ChatEngine", "MLXModelManager", "get_model_manager"]


def __getattr__(name):
    if name == "ChatEngine":
        from core.chat_engine import ChatEngine
        return ChatEngine
    if name in {"MLXModelManager", "get_model_manager"}:
        from core import model
        return getattr(model, name)
    raise AttributeError(name)
