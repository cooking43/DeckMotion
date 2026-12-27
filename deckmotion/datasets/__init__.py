"""Portable access to paired DeckMotion data. Training dependencies are optional."""

from .corpus import Clip, Corpus, window_intervals

__all__ = ["Clip", "Corpus", "window_intervals"]
