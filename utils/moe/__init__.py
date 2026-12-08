"""Mixture-of-experts code for pMoE_vs_Dense.ipynb.

wrn.py      Wide ResNet (the plain CNN and the shared building blocks)
pmoe.py     pMoE: patch-level routing inside a WRN (Chowdhury et al., ICML 2023)
data.py     images in memory, class-balanced subsets, tf.data pipelines
runs.py     train one model, score it on train / val / test
reference_gate.py  the pMoE paper's own gate layer, only used to test pmoe.PatchGate
"""
