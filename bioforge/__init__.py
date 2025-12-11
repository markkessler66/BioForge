"""
BioForge: GPU-accelerated synthetic genomic data generation for ML
"""

__version__ = "0.1.0"
__author__ = "Mark Kessler"

from bioforge.generators.dna import DNAGenerator
from bioforge.generators.protein import ProteinGenerator

__all__ = ["DNAGenerator", "ProteinGenerator"]
