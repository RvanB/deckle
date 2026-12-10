"""Test helper: reach any function of the two tools by name, whichever script holds it."""
from deckle.imaging import separate
from deckle.imaging import upscale


def __getattr__(name):
    for module in (separate, upscale):
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(name)
