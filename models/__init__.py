"""Model wrappers are imported only when needed for inference."""

__all__ = ['LanguageModel', 'InstructionGenerator', 'VisionModel']


def __getattr__(name):
    if name == 'VisionModel':
        from .vision_model import VisionModel
        return VisionModel
    if name in ('LanguageModel', 'InstructionGenerator'):
        from . import language_model
        return getattr(language_model, name)
    raise AttributeError(name)
