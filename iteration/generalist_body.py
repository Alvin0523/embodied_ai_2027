"""Bijective scalar coordinates for the three continuous body velocity channels."""
import torch

def warp(v):
    """Transform physical body commands before train-only affine normalization."""
    return v + .04 * v / (.01 + v.abs())

def unwarp(w):
    """Invert the coordinates after affine denormalization."""
    y = w.double()
    b = .05 - y.abs()
    return (.02 * y / ((b.square() + .04 * y.abs()).sqrt() + b)).to(w.dtype)
