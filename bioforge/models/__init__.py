"""
bioforge.models - Evolutionary and population genetics models.

This module provides realistic simulation of biological processes at multiple scales:

Substitution Models (evolution.py)
----------------------------------
- JC69, K80, HKY85, GTR: Standard nucleotide substitution models

Rate Heterogeneity (rates.py)
-----------------------------
- GammaRates: Discrete gamma rate variation
- InvariantSites: Proportion of constant sites
- GammaInvariant: Combined Γ+I model
- FreeRates: Arbitrary rate categories
- CodonRates: dN/dS variation for selection analysis

Indel Models (indels.py)
------------------------
- IndelModel: General insertion/deletion with length distributions
- TKF91, TKF92: Probabilistic indel models

Genome Evolution (genome.py)
----------------------------
- BirthDeathModel: Gene duplication and loss
- WholeGenomeDuplication: WGD and polyploidy
- SegmentalDuplication: Local duplications
- GeneConversion: Concerted evolution between paralogs

Recombination (recombination.py)
--------------------------------
- RecombinationMap: Position-specific recombination rates
- Recombinator: Crossover and gene conversion
- AncestralRecombinationGraph: ARG simulation

Population Genetics (population.py)
-----------------------------------
- Coalescent: Standard coalescent simulation
- StructuredCoalescent: Multiple populations with migration
- SelectionModel: Purifying, positive, balancing selection
- DemographicModel: Pre-defined demographic scenarios

Noise and Error Models (noise.py)
---------------------------------
- SequencingErrorModel: Platform-specific base-calling errors
- MissingDataModel: Random and block missingness patterns
- CoverageBiasModel: GC bias, low-coverage noise
- ContaminationModel: Foreign sequence injection
- AlignmentArtifactModel: Gap placement errors
- NoiseLayer: Composite layer combining all noise sources
"""

# Substitution models
from bioforge.models.evolution import (
    SubstitutionModel,
    JC69,
    K80,
    HKY85,
    GTR,
)

# Rate heterogeneity
from bioforge.models.rates import (
    SiteRates,
    GammaRates,
    InvariantSites,
    GammaInvariant,
    FreeRates,
    CodonRates,
)

# Indel models
from bioforge.models.indels import (
    IndelEvent,
    IndelModel,
    TKF91,
    TKF92,
)

# Genome evolution
from bioforge.models.genome import (
    Gene,
    GenomeState,
    DuplicationEvent,
    BirthDeathModel,
    WholeGenomeDuplication,
    SegmentalDuplication,
    GeneConversion,
)

# Recombination
from bioforge.models.recombination import (
    RecombinationEvent,
    HaplotypeBlock,
    RecombinationMap,
    Recombinator,
    AncestralRecombinationGraph,
    IntrageneRecombination,
)

# Population genetics
from bioforge.models.population import (
    SelectionType,
    DemographicEvent,
    CoalescentNode,
    PopulationConfig,
    Coalescent,
    StructuredCoalescent,
    SelectionModel,
    DemographicModel,
)

# Noise and error models
from bioforge.models.noise import (
    Platform,
    ErrorProfile,
    SequencingErrorModel,
    MissingDataModel,
    CoverageBiasModel,
    ContaminationModel,
    AlignmentArtifactModel,
    NoiseLayer,
)

# Tree generation
from bioforge.models.tree import (
    TreeNode,
    Tree,
    TreeGenerator,
)

# Structural variants
from bioforge.models.structural_variants import (
    SVType,
    StructuralVariant,
    SVResult,
    StructuralVariantModel,
    reverse_complement,
)

__all__ = [
    # Substitution
    "SubstitutionModel",
    "JC69",
    "K80", 
    "HKY85",
    "GTR",
    # Rates
    "SiteRates",
    "GammaRates",
    "InvariantSites",
    "GammaInvariant",
    "FreeRates",
    "CodonRates",
    # Indels
    "IndelEvent",
    "IndelModel",
    "TKF91",
    "TKF92",
    # Genome
    "Gene",
    "GenomeState",
    "DuplicationEvent",
    "BirthDeathModel",
    "WholeGenomeDuplication",
    "SegmentalDuplication",
    "GeneConversion",
    # Recombination
    "RecombinationEvent",
    "HaplotypeBlock",
    "RecombinationMap",
    "Recombinator",
    "AncestralRecombinationGraph",
    "IntrageneRecombination",
    # Population
    "SelectionType",
    "DemographicEvent",
    "CoalescentNode",
    "PopulationConfig",
    "Coalescent",
    "StructuredCoalescent",
    "SelectionModel",
    "DemographicModel",
    # Noise
    "Platform",
    "ErrorProfile",
    "SequencingErrorModel",
    "MissingDataModel",
    "CoverageBiasModel",
    "ContaminationModel",
    "AlignmentArtifactModel",
    "NoiseLayer",
    # Tree
    "TreeNode",
    "Tree",
    "TreeGenerator",
    # Structural variants
    "SVType",
    "StructuralVariant",
    "SVResult",
    "StructuralVariantModel",
    "reverse_complement",
]
