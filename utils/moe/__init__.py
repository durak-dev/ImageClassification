"""Mixture-of-experts code.

wrn.py      Wide ResNet (the plain CNN and the shared building blocks)
pmoe.py     pMoE: patch-level routing inside a WRN (Chowdhury et al., ICML 2023)
mge.py      MGE-CNN: granularity-specific experts (Zhang et al., ICCV 2019)
data.py     images in memory, class-balanced subsets, tf.data pipelines
runs.py     train / evaluate one configuration, results table, analysis helpers
reference_gate.py  the pMoE paper's own gate layer, only used to test pmoe.PatchGate
"""
