"""Workstation-side extraction from the frozen encoders (ADR-0004 decisions 9 and 12): ``latents`` (S11, every
matrix A on one device), ``attribution`` (exact grid attribution and Grad-CAM) and ``etm_passes`` (perturbed
forward passes for ETM). Rows the encoder never saw are processed only here, never in a cloud.
"""
