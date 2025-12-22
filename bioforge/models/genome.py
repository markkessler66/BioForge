"""
Genome-level evolutionary processes.

Implements gene family evolution including:
- Gene duplication and loss (birth-death models)
- Whole genome duplication (WGD/polyploidy)
- Segmental duplications
- Gene conversion between paralogs
"""

import numpy as np
from typing import Optional, List, Dict, Tuple, Literal, Union
from dataclasses import dataclass, field
from enum import Enum


class DuplicationEvent(Enum):
    """Types of duplication events."""
    TANDEM = "tandem"           # Local duplication
    SEGMENTAL = "segmental"     # Large chromosomal segment
    WGD = "wgd"                 # Whole genome duplication
    RETRO = "retrotransposition"  # RNA-mediated


@dataclass
class Gene:
    """Representation of a gene with evolutionary history."""
    gene_id: str
    sequence: np.ndarray        # Index-encoded sequence
    parent_id: Optional[str] = None
    birth_time: float = 0.0     # Time of origin
    copy_number: int = 1
    ploidy: int = 1             # Current ploidy level
    is_functional: bool = True  # False = pseudogene
    duplication_type: Optional[DuplicationEvent] = None


@dataclass
class GenomeState:
    """State of a genome at a point in time."""
    genes: Dict[str, Gene] = field(default_factory=dict)
    ploidy: int = 1
    time: float = 0.0
    wgd_events: List[float] = field(default_factory=list)


class BirthDeathModel:
    """
    Gene family evolution via birth-death process.
    
    Models gene duplication (birth) and gene loss (death) along
    a phylogenetic tree. Fundamental for modeling gene family size evolution.
    
    Parameters
    ----------
    duplication_rate : float
        Rate of gene duplication per gene per unit time (λ).
    loss_rate : float
        Rate of gene loss per gene per unit time (μ).
    
    Example
    -------
    >>> model = BirthDeathModel(duplication_rate=0.001, loss_rate=0.002, seed=42)
    >>> genome = model.evolve_family(ancestral_gene, branch_length=100)
    """
    
    def __init__(
        self,
        duplication_rate: float = 0.001,
        loss_rate: float = 0.001,
        neofunctionalization_prob: float = 0.1,
        pseudogenization_rate: float = 0.0005,
        seed: Optional[int] = None
    ):
        """
        Initialize birth-death model.
        
        Parameters
        ----------
        duplication_rate : float
            λ - rate of duplication per gene per unit time.
        loss_rate : float
            μ - rate of complete gene loss.
        neofunctionalization_prob : float
            Probability that a duplicate gains new function.
        pseudogenization_rate : float
            Rate at which duplicates become pseudogenes.
        seed : int, optional
            Random seed.
        """
        if duplication_rate < 0 or loss_rate < 0:
            raise ValueError("Rates must be non-negative")
        
        self.duplication_rate = duplication_rate  # λ
        self.loss_rate = loss_rate                # μ
        self.neofunctionalization_prob = neofunctionalization_prob
        self.pseudogenization_rate = pseudogenization_rate
        self._rng = np.random.default_rng(seed)
        self._next_gene_id = 0
    
    def _new_gene_id(self) -> str:
        """Generate unique gene ID."""
        self._next_gene_id += 1
        return f"gene_{self._next_gene_id:06d}"
    
    def evolve_family(
        self,
        ancestral_gene: np.ndarray,
        branch_length: float,
        initial_copy_number: int = 1
    ) -> List[Gene]:
        """
        Evolve a gene family along a branch.
        
        Parameters
        ----------
        ancestral_gene : np.ndarray
            Ancestral sequence (index-encoded).
        branch_length : float
            Evolutionary time.
        initial_copy_number : int
            Starting number of copies.
            
        Returns
        -------
        genes : list of Gene
            Surviving genes at end of branch.
        """
        # Initialize gene family
        genes = []
        for i in range(initial_copy_number):
            genes.append(Gene(
                gene_id=self._new_gene_id(),
                sequence=ancestral_gene.copy(),
                birth_time=0.0
            ))
        
        # Simulate continuous time birth-death process
        current_time = 0.0
        
        while current_time < branch_length and len(genes) > 0:
            n_genes = len(genes)
            
            # Total rate of any event
            total_dup_rate = self.duplication_rate * n_genes
            total_loss_rate = self.loss_rate * n_genes
            total_rate = total_dup_rate + total_loss_rate
            
            if total_rate == 0:
                break
            
            # Time to next event (exponential)
            wait_time = self._rng.exponential(1.0 / total_rate)
            current_time += wait_time
            
            if current_time > branch_length:
                break
            
            # Determine event type
            if self._rng.random() < total_dup_rate / total_rate:
                # Duplication event
                parent_idx = self._rng.integers(0, n_genes)
                parent = genes[parent_idx]
                
                new_gene = Gene(
                    gene_id=self._new_gene_id(),
                    sequence=parent.sequence.copy(),
                    parent_id=parent.gene_id,
                    birth_time=current_time,
                    duplication_type=DuplicationEvent.TANDEM
                )
                
                # Check for neofunctionalization or pseudogenization
                if self._rng.random() < self.neofunctionalization_prob:
                    # New function - faster evolution (mark for different rates)
                    pass
                
                genes.append(new_gene)
            else:
                # Loss event
                loss_idx = self._rng.integers(0, n_genes)
                genes.pop(loss_idx)
        
        # Apply pseudogenization to survivors
        for gene in genes:
            pseudo_prob = 1 - np.exp(-self.pseudogenization_rate * branch_length)
            if self._rng.random() < pseudo_prob:
                gene.is_functional = False
        
        return genes
    
    def expected_family_size(self, t: float, n0: int = 1) -> float:
        """
        Expected number of genes after time t.
        
        E[N(t)] = n0 * exp((λ-μ)t)
        """
        return n0 * np.exp((self.duplication_rate - self.loss_rate) * t)
    
    def survival_probability(self, t: float) -> float:
        """
        Probability that a gene family survives (has ≥1 member) at time t.
        
        For λ ≠ μ: P = (λ-μ) / (λ - μ*exp((λ-μ)t))
        """
        lam, mu = self.duplication_rate, self.loss_rate
        if abs(lam - mu) < 1e-10:
            # λ = μ case
            return 1 / (1 + mu * t)
        else:
            diff = lam - mu
            return diff / (lam - mu * np.exp(diff * t))


class WholeGenomeDuplication:
    """
    Whole genome duplication (WGD) and polyploidy events.
    
    Models the immediate doubling of all genes followed by
    diploidization (returning to diploid gene content through loss).
    
    Supports:
    - Autopolyploidy: WGD within species
    - Allopolyploidy: WGD via hybridization (not yet implemented)
    
    Example
    -------
    >>> wgd = WholeGenomeDuplication(retention_rate=0.3, seed=42)
    >>> new_genome = wgd.duplicate_genome(genome, time=50.0)
    """
    
    def __init__(
        self,
        retention_rate: float = 0.2,
        retention_bias: Optional[Dict[str, float]] = None,
        diploidization_rate: float = 0.01,
        seed: Optional[int] = None
    ):
        """
        Initialize WGD model.
        
        Parameters
        ----------
        retention_rate : float
            Baseline probability of retaining both copies of a gene.
            Most genes return to single copy.
        retention_bias : dict, optional
            Category-specific retention biases. E.g., {"transcription_factor": 0.5}
        diploidization_rate : float
            Rate of returning to diploid state per gene per unit time.
        seed : int, optional
            Random seed.
        """
        if not 0 <= retention_rate <= 1:
            raise ValueError("retention_rate must be between 0 and 1")
        
        self.retention_rate = retention_rate
        self.retention_bias = retention_bias or {}
        self.diploidization_rate = diploidization_rate
        self._rng = np.random.default_rng(seed)
        self._next_gene_id = 0
    
    def _new_gene_id(self, base_id: str, suffix: str) -> str:
        """Generate ID for duplicated gene."""
        return f"{base_id}_{suffix}"
    
    def duplicate_genome(
        self,
        genes: List[Gene],
        time_since_wgd: float = 0.0
    ) -> Tuple[List[Gene], Dict[str, str]]:
        """
        Perform whole genome duplication.
        
        Parameters
        ----------
        genes : list of Gene
            Input genes before WGD.
        time_since_wgd : float
            Time elapsed since WGD (for modeling diploidization).
            
        Returns
        -------
        duplicated_genes : list of Gene
            Genes after WGD (some may be lost to diploidization).
        ohnolog_pairs : dict
            Mapping of gene_id to its ohnolog (WGD duplicate) ID.
        """
        duplicated = []
        ohnolog_pairs = {}
        
        for gene in genes:
            # Duplicate the gene
            original = Gene(
                gene_id=self._new_gene_id(gene.gene_id, "a"),
                sequence=gene.sequence.copy(),
                parent_id=gene.gene_id,
                birth_time=gene.birth_time,
                copy_number=gene.copy_number,
                ploidy=gene.ploidy * 2,
                is_functional=gene.is_functional,
                duplication_type=DuplicationEvent.WGD
            )
            
            duplicate = Gene(
                gene_id=self._new_gene_id(gene.gene_id, "b"),
                sequence=gene.sequence.copy(),
                parent_id=gene.gene_id,
                birth_time=gene.birth_time,
                copy_number=gene.copy_number,
                ploidy=gene.ploidy * 2,
                is_functional=gene.is_functional,
                duplication_type=DuplicationEvent.WGD
            )
            
            # Apply diploidization based on time since WGD
            retain_prob = self.retention_rate
            if time_since_wgd > 0:
                # Probability decreases over time
                retain_prob *= np.exp(-self.diploidization_rate * time_since_wgd)
            
            if self._rng.random() < retain_prob:
                # Keep both copies
                duplicated.append(original)
                duplicated.append(duplicate)
                ohnolog_pairs[original.gene_id] = duplicate.gene_id
                ohnolog_pairs[duplicate.gene_id] = original.gene_id
            else:
                # Return to single copy (randomly choose which survives)
                survivor = original if self._rng.random() < 0.5 else duplicate
                survivor.ploidy = gene.ploidy  # Back to original ploidy
                duplicated.append(survivor)
        
        return duplicated, ohnolog_pairs
    
    def simulate_autopolyploidy(
        self,
        genes: List[Gene],
        generations: int = 1000,
        diploidization_per_gen: float = 0.001
    ) -> List[Gene]:
        """
        Simulate autopolyploidy with gradual diploidization.
        
        Autopolyploidy: WGD within a species, leading to immediate tetraploidy
        followed by gradual return to functional diploidy.
        
        Parameters
        ----------
        genes : list of Gene
            Input genome.
        generations : int
            Number of generations to simulate post-WGD.
        diploidization_per_gen : float
            Per-generation probability of losing one copy.
            
        Returns
        -------
        final_genes : list of Gene
            Genome after diploidization process.
        """
        # Initial WGD
        current_genes, ohnologs = self.duplicate_genome(genes, time_since_wgd=0)
        
        # Track which genes still have both copies
        pairs = set()
        for g1, g2 in ohnologs.items():
            pair = tuple(sorted([g1, g2]))
            pairs.add(pair)
        
        # Gradual diploidization
        for gen in range(generations):
            lost_pairs = set()
            for pair in pairs:
                if self._rng.random() < diploidization_per_gen:
                    # Lose one copy
                    g1, g2 = pair
                    lost_pairs.add(pair)
                    
                    # Remove one gene from current_genes
                    current_genes = [
                        g for g in current_genes 
                        if g.gene_id not in (g1, g2) or g.gene_id == (g1 if self._rng.random() < 0.5 else g2)
                    ]
            
            pairs -= lost_pairs
        
        return current_genes


class SegmentalDuplication:
    """
    Segmental duplication model.
    
    Simulates duplication of contiguous chromosomal regions,
    a major source of new genes and gene family expansion.
    
    Example
    -------
    >>> seg = SegmentalDuplication(mean_size=5, seed=42)
    >>> duplicated, events = seg.duplicate_segment(genes, target_genes=3)
    """
    
    def __init__(
        self,
        duplication_rate: float = 0.0001,
        mean_size: int = 3,
        max_size: int = 20,
        seed: Optional[int] = None
    ):
        """
        Initialize segmental duplication model.
        
        Parameters
        ----------
        duplication_rate : float
            Rate of segmental duplications per genome per unit time.
        mean_size : int
            Mean number of genes in a duplicated segment.
        max_size : int
            Maximum segment size.
        seed : int, optional
            Random seed.
        """
        self.duplication_rate = duplication_rate
        self.mean_size = mean_size
        self.max_size = max_size
        self._rng = np.random.default_rng(seed)
        self._next_id = 0
    
    def duplicate_segment(
        self,
        genes: List[Gene],
        segment_start: Optional[int] = None,
        segment_size: Optional[int] = None
    ) -> Tuple[List[Gene], List[Tuple[str, str]]]:
        """
        Duplicate a contiguous segment of genes.
        
        Parameters
        ----------
        genes : list of Gene
            Ordered list of genes (by chromosomal position).
        segment_start : int, optional
            Start index of segment. Random if not provided.
        segment_size : int, optional
            Size of segment. Sampled from geometric if not provided.
            
        Returns
        -------
        new_genes : list of Gene
            Updated gene list with duplicated segment.
        paralog_pairs : list of (str, str)
            Pairs of original and duplicated gene IDs.
        """
        if len(genes) == 0:
            return genes, []
        
        # Sample segment parameters if not provided
        if segment_size is None:
            segment_size = min(
                self._rng.geometric(1.0 / self.mean_size),
                self.max_size,
                len(genes)
            )
        
        if segment_start is None:
            max_start = max(0, len(genes) - segment_size)
            segment_start = self._rng.integers(0, max_start + 1)
        
        # Duplicate the segment
        segment = genes[segment_start:segment_start + segment_size]
        new_genes = genes.copy()
        paralog_pairs = []
        
        for gene in segment:
            self._next_id += 1
            new_gene = Gene(
                gene_id=f"{gene.gene_id}_sd{self._next_id}",
                sequence=gene.sequence.copy(),
                parent_id=gene.gene_id,
                birth_time=gene.birth_time,
                copy_number=gene.copy_number + 1,
                duplication_type=DuplicationEvent.SEGMENTAL
            )
            new_genes.append(new_gene)
            paralog_pairs.append((gene.gene_id, new_gene.gene_id))
        
        return new_genes, paralog_pairs
    
    def evolve_with_segmental_duplications(
        self,
        genes: List[Gene],
        branch_length: float
    ) -> Tuple[List[Gene], List[List[Tuple[str, str]]]]:
        """
        Simulate segmental duplications along a branch.
        
        Returns final genes and history of all duplication events.
        """
        current_genes = genes.copy()
        all_events = []
        
        # Number of segmental duplications (Poisson)
        expected_events = self.duplication_rate * branch_length
        n_events = self._rng.poisson(expected_events)
        
        for _ in range(n_events):
            current_genes, pairs = self.duplicate_segment(current_genes)
            all_events.append(pairs)
        
        return current_genes, all_events


class GeneConversion:
    """
    Gene conversion between paralogs.
    
    Non-reciprocal transfer of genetic information between
    homologous sequences, causing them to become more similar.
    Common after gene duplication.
    
    Example
    -------
    >>> gc = GeneConversion(conversion_rate=0.001, tract_length=100, seed=42)
    >>> converted = gc.convert(donor_seq, acceptor_seq)
    """
    
    def __init__(
        self,
        conversion_rate: float = 0.0001,
        tract_length: int = 50,
        tract_length_sd: float = 20.0,
        seed: Optional[int] = None
    ):
        """
        Initialize gene conversion model.
        
        Parameters
        ----------
        conversion_rate : float
            Rate of gene conversion events per pair per unit time.
        tract_length : int
            Mean length of converted tract.
        tract_length_sd : float
            Standard deviation of tract length.
        seed : int, optional
            Random seed.
        """
        self.conversion_rate = conversion_rate
        self.tract_length = tract_length
        self.tract_length_sd = tract_length_sd
        self._rng = np.random.default_rng(seed)
    
    def convert(
        self,
        donor: np.ndarray,
        acceptor: np.ndarray,
        start_pos: Optional[int] = None
    ) -> Tuple[np.ndarray, int, int]:
        """
        Apply gene conversion from donor to acceptor.
        
        A tract from the donor replaces the corresponding region in acceptor.
        
        Parameters
        ----------
        donor : np.ndarray
            Donor sequence (source of information).
        acceptor : np.ndarray
            Acceptor sequence (receives converted tract).
        start_pos : int, optional
            Start position of conversion. Random if not provided.
            
        Returns
        -------
        converted : np.ndarray
            Acceptor sequence after conversion.
        start : int
            Start position of converted tract.
        end : int
            End position of converted tract.
        """
        min_len = min(len(donor), len(acceptor))
        
        # Sample tract length (truncated normal)
        tract_len = int(max(1, self._rng.normal(self.tract_length, self.tract_length_sd)))
        tract_len = min(tract_len, min_len)
        
        # Sample start position
        if start_pos is None:
            start_pos = self._rng.integers(0, min_len - tract_len + 1)
        
        end_pos = start_pos + tract_len
        
        # Apply conversion
        converted = acceptor.copy()
        converted[start_pos:end_pos] = donor[start_pos:end_pos]
        
        return converted, start_pos, end_pos
    
    def apply_conversions(
        self,
        paralogs: List[Gene],
        branch_length: float
    ) -> List[Gene]:
        """
        Apply gene conversion events among a set of paralogs.
        
        Paralogs can exchange genetic information, causing concerted evolution.
        """
        if len(paralogs) < 2:
            return paralogs
        
        genes = [Gene(
            gene_id=g.gene_id,
            sequence=g.sequence.copy(),
            parent_id=g.parent_id,
            birth_time=g.birth_time,
            copy_number=g.copy_number,
            is_functional=g.is_functional,
            duplication_type=g.duplication_type
        ) for g in paralogs]
        
        # Expected number of conversion events
        n_pairs = len(genes) * (len(genes) - 1) / 2
        expected_events = self.conversion_rate * n_pairs * branch_length
        n_events = self._rng.poisson(expected_events)
        
        for _ in range(n_events):
            # Choose random donor and acceptor
            indices = self._rng.choice(len(genes), size=2, replace=False)
            donor_idx, acceptor_idx = indices[0], indices[1]
            
            converted_seq, _, _ = self.convert(
                genes[donor_idx].sequence,
                genes[acceptor_idx].sequence
            )
            genes[acceptor_idx].sequence = converted_seq
        
        return genes

