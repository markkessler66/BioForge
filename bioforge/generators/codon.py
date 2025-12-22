"""
Codon-aware sequence generation for protein-coding DNA.

Generates coding sequences with proper reading frames, start/stop codons,
and codon usage biases.
"""

import numpy as np
from typing import Optional, Union, List, Dict, Literal, Tuple
from dataclasses import dataclass

try:
    import cupy as cp
    HAS_CUDA = True
except ImportError:
    HAS_CUDA = False


# Standard genetic code (DNA codons -> amino acids)
GENETIC_CODE = {
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
    'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
    'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
    'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
}

# Reverse mapping: amino acid -> list of codons
AA_TO_CODONS = {}
for codon, aa in GENETIC_CODE.items():
    if aa not in AA_TO_CODONS:
        AA_TO_CODONS[aa] = []
    AA_TO_CODONS[aa].append(codon)

# Stop codons
STOP_CODONS = ['TAA', 'TAG', 'TGA']

# Start codon
START_CODON = 'ATG'

# Human codon usage frequencies (per thousand)
# From https://www.kazusa.or.jp/codon/
HUMAN_CODON_USAGE = {
    'TTT': 17.6, 'TTC': 20.3, 'TTA': 7.7, 'TTG': 12.9,
    'TCT': 15.2, 'TCC': 17.7, 'TCA': 12.2, 'TCG': 4.4,
    'TAT': 12.2, 'TAC': 15.3, 'TAA': 1.0, 'TAG': 0.8,
    'TGT': 10.6, 'TGC': 12.6, 'TGA': 1.6, 'TGG': 13.2,
    'CTT': 13.2, 'CTC': 19.6, 'CTA': 7.2, 'CTG': 39.6,
    'CCT': 17.5, 'CCC': 19.8, 'CCA': 16.9, 'CCG': 6.9,
    'CAT': 10.9, 'CAC': 15.1, 'CAA': 12.3, 'CAG': 34.2,
    'CGT': 4.5, 'CGC': 10.4, 'CGA': 6.2, 'CGG': 11.4,
    'ATT': 16.0, 'ATC': 20.8, 'ATA': 7.5, 'ATG': 22.0,
    'ACT': 13.1, 'ACC': 18.9, 'ACA': 15.1, 'ACG': 6.1,
    'AAT': 17.0, 'AAC': 19.1, 'AAA': 24.4, 'AAG': 31.9,
    'AGT': 12.1, 'AGC': 19.5, 'AGA': 12.2, 'AGG': 12.0,
    'GTT': 11.0, 'GTC': 14.5, 'GTA': 7.1, 'GTG': 28.1,
    'GCT': 18.4, 'GCC': 27.7, 'GCA': 15.8, 'GCG': 7.4,
    'GAT': 21.8, 'GAC': 25.1, 'GAA': 29.0, 'GAG': 39.6,
    'GGT': 10.8, 'GGC': 22.2, 'GGA': 16.5, 'GGG': 16.5,
}

# E. coli codon usage
ECOLI_CODON_USAGE = {
    'TTT': 22.4, 'TTC': 16.5, 'TTA': 14.0, 'TTG': 13.8,
    'TCT': 8.5, 'TCC': 8.8, 'TCA': 7.6, 'TCG': 8.8,
    'TAT': 16.4, 'TAC': 12.2, 'TAA': 2.0, 'TAG': 0.3,
    'TGT': 5.2, 'TGC': 6.5, 'TGA': 1.0, 'TGG': 15.3,
    'CTT': 11.1, 'CTC': 11.0, 'CTA': 4.0, 'CTG': 52.6,
    'CCT': 7.1, 'CCC': 5.6, 'CCA': 8.5, 'CCG': 22.7,
    'CAT': 12.9, 'CAC': 9.7, 'CAA': 15.5, 'CAG': 29.0,
    'CGT': 20.9, 'CGC': 21.6, 'CGA': 3.7, 'CGG': 5.7,
    'ATT': 30.3, 'ATC': 24.6, 'ATA': 5.0, 'ATG': 27.8,
    'ACT': 9.0, 'ACC': 23.0, 'ACA': 7.6, 'ACG': 14.5,
    'AAT': 18.3, 'AAC': 21.5, 'AAA': 33.6, 'AAG': 10.7,
    'AGT': 9.0, 'AGC': 16.1, 'AGA': 2.4, 'AGG': 1.5,
    'GTT': 18.4, 'GTC': 15.2, 'GTA': 10.9, 'GTG': 26.0,
    'GCT': 15.5, 'GCC': 25.4, 'GCA': 20.5, 'GCG': 32.8,
    'GAT': 32.3, 'GAC': 19.1, 'GAA': 39.4, 'GAG': 18.0,
    'GGT': 24.7, 'GGC': 28.8, 'GGA': 8.4, 'GGG': 11.2,
}


def _codon_to_indices(codon: str) -> np.ndarray:
    """Convert codon string to index array."""
    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    return np.array([mapping[b] for b in codon], dtype=np.uint8)


def _indices_to_codon(indices: np.ndarray) -> str:
    """Convert index array to codon string."""
    nucleotides = ['A', 'C', 'G', 'T']
    return ''.join(nucleotides[i] for i in indices)


@dataclass
class CodonMetadata:
    """Metadata for generated coding sequences."""
    n_codons: int
    gc_content: float
    has_start_codon: bool
    has_stop_codon: bool
    organism: Optional[str]
    seed: Optional[int]


class CodonGenerator:
    """
    Generate synthetic protein-coding DNA sequences with realistic codon usage.
    
    Features:
    - Proper reading frame (divisible by 3)
    - Optional start/stop codons
    - Organism-specific codon bias
    - Translation to protein sequences
    
    Example
    -------
    >>> gen = CodonGenerator(organism="human", seed=42)
    >>> 
    >>> # Generate coding sequences with start/stop codons
    >>> cds = gen.generate(n=100, n_codons=100, add_start=True, add_stop=True)
    >>> print(cds.shape)  # (100, 303) = 100 codons + start + stop
    >>> 
    >>> # Translate to protein
    >>> proteins = gen.translate(cds)
    >>> print(proteins[0])  # "MXXX...X*"
    >>> 
    >>> # Generate from amino acid sequence
    >>> protein = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTK"
    >>> dna = gen.from_protein(protein)
    """
    
    # Nucleotide lookup
    NUCLEOTIDES = np.array(['A', 'C', 'G', 'T'], dtype='U1')
    NUC_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    
    def __init__(
        self,
        organism: Optional[str] = None,
        codon_usage: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
        use_gpu: bool = False
    ):
        """
        Initialize the codon generator.
        
        Parameters
        ----------
        organism : str, optional
            Pre-defined organism for codon usage ("human", "ecoli").
            Overridden if codon_usage is provided.
        codon_usage : dict, optional
            Custom codon usage frequencies (codon -> frequency).
        seed : int, optional
            Random seed for reproducibility.
        use_gpu : bool
            Use GPU acceleration if available.
        """
        self.organism = organism
        self.seed = seed
        self.use_gpu = use_gpu and HAS_CUDA
        
        # Set up codon usage
        if codon_usage is not None:
            self._codon_usage = codon_usage
        elif organism == "human":
            self._codon_usage = HUMAN_CODON_USAGE
        elif organism == "ecoli":
            self._codon_usage = ECOLI_CODON_USAGE
        else:
            # Uniform usage
            self._codon_usage = {codon: 1.0 for codon in GENETIC_CODE.keys()}
        
        # Build probability tables per amino acid
        self._codon_probs = self._build_codon_probabilities()
        
        # All codons (excluding stops) for random generation
        self._all_codons = [c for c in GENETIC_CODE.keys() if GENETIC_CODE[c] != '*']
        self._all_codon_probs = self._build_all_codon_probs()
        
        # Set up random generator
        if self.use_gpu:
            self._rng = cp.random.default_rng(seed)
            self._xp = cp
        else:
            self._rng = np.random.default_rng(seed)
            self._xp = np
    
    def _build_codon_probabilities(self) -> Dict[str, Tuple[List[str], np.ndarray]]:
        """Build per-amino-acid codon probability tables."""
        probs = {}
        
        for aa, codons in AA_TO_CODONS.items():
            if aa == '*':  # Skip stop codons
                continue
            
            # Get usage frequencies for this amino acid's codons
            freqs = np.array([self._codon_usage.get(c, 1.0) for c in codons])
            
            # Normalize to probabilities
            probs[aa] = (codons, freqs / freqs.sum())
        
        return probs
    
    def _build_all_codon_probs(self) -> np.ndarray:
        """Build probability distribution over all codons (excluding stops)."""
        freqs = np.array([self._codon_usage.get(c, 1.0) for c in self._all_codons])
        return freqs / freqs.sum()
    
    def generate(
        self,
        n: int,
        n_codons: int,
        add_start: bool = True,
        add_stop: bool = True,
        encoding: Literal["index", "string"] = "index",
        return_metadata: bool = False
    ) -> Union[np.ndarray, List[str], tuple]:
        """
        Generate random coding sequences.
        
        Parameters
        ----------
        n : int
            Number of sequences to generate.
        n_codons : int
            Number of codons (excluding start/stop).
        add_start : bool
            Add ATG start codon at beginning.
        add_stop : bool
            Add stop codon at end.
        encoding : str
            Output format: "index" or "string".
        return_metadata : bool
            If True, return (sequences, metadata).
            
        Returns
        -------
        sequences : np.ndarray or list
            Generated coding sequences.
        metadata : CodonMetadata, optional
            Generation metadata if return_metadata=True.
        """
        total_codons = n_codons + (1 if add_start else 0) + (1 if add_stop else 0)
        length = total_codons * 3
        
        # Generate sequences
        sequences = np.zeros((n, length), dtype=np.uint8)
        
        for i in range(n):
            pos = 0
            
            # Add start codon
            if add_start:
                sequences[i, pos:pos+3] = _codon_to_indices(START_CODON)
                pos += 3
            
            # Generate random codons
            codon_indices = self._rng.choice(
                len(self._all_codons),
                size=n_codons,
                p=self._all_codon_probs
            )
            
            for idx in codon_indices:
                codon = self._all_codons[idx]
                sequences[i, pos:pos+3] = _codon_to_indices(codon)
                pos += 3
            
            # Add stop codon
            if add_stop:
                stop = self._rng.choice(STOP_CODONS)
                sequences[i, pos:pos+3] = _codon_to_indices(stop)
        
        # Convert to requested encoding
        if encoding == "string":
            result = [''.join(self.NUCLEOTIDES[idx] for idx in seq) 
                     for seq in sequences]
        else:
            result = sequences
        
        if return_metadata:
            # Calculate actual GC content
            gc = np.mean((sequences == 1) | (sequences == 2))
            
            metadata = CodonMetadata(
                n_codons=total_codons,
                gc_content=gc,
                has_start_codon=add_start,
                has_stop_codon=add_stop,
                organism=self.organism,
                seed=self.seed
            )
            return result, metadata
        
        return result
    
    def from_protein(
        self,
        protein: Union[str, List[str]],
        add_stop: bool = True,
        encoding: Literal["index", "string"] = "index"
    ) -> Union[np.ndarray, List[str], str]:
        """
        Generate coding sequence from protein sequence.
        
        Uses codon usage bias to select synonymous codons.
        
        Parameters
        ----------
        protein : str or list of str
            Amino acid sequence(s). Use standard one-letter codes.
        add_stop : bool
            Add stop codon at end.
        encoding : str
            Output format: "index" or "string".
            
        Returns
        -------
        cds : np.ndarray, str, or list
            Coding DNA sequence(s).
            
        Example
        -------
        >>> gen = CodonGenerator(organism="human", seed=42)
        >>> cds = gen.from_protein("MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTK")
        >>> print(len(cds))  # 41 * 3 = 123 (+ 3 if add_stop)
        """
        single = isinstance(protein, str)
        if single:
            proteins = [protein]
        else:
            proteins = protein
        
        results = []
        
        for prot in proteins:
            codons = []
            
            for aa in prot.upper():
                if aa == '*':
                    # Stop codon
                    codons.append(self._rng.choice(STOP_CODONS))
                elif aa in self._codon_probs:
                    codon_list, probs = self._codon_probs[aa]
                    codon = self._rng.choice(codon_list, p=probs)
                    codons.append(codon)
                else:
                    raise ValueError(f"Unknown amino acid: {aa}")
            
            if add_stop and (not prot.endswith('*')):
                codons.append(self._rng.choice(STOP_CODONS))
            
            # Convert to sequence
            dna = ''.join(codons)
            
            if encoding == "index":
                result = np.array([self.NUC_TO_IDX[b] for b in dna], dtype=np.uint8)
            else:
                result = dna
            
            results.append(result)
        
        if single:
            return results[0]
        
        if encoding == "index":
            # Stack if all same length
            lengths = [len(r) for r in results]
            if len(set(lengths)) == 1:
                return np.stack(results)
        
        return results
    
    def translate(
        self,
        sequences: Union[np.ndarray, List[str], str],
        reading_frame: int = 0
    ) -> Union[str, List[str]]:
        """
        Translate coding sequences to protein.
        
        Parameters
        ----------
        sequences : np.ndarray, list, or str
            DNA sequence(s) in index or string format.
        reading_frame : int
            Reading frame offset (0, 1, or 2).
            
        Returns
        -------
        proteins : str or list of str
            Translated protein sequence(s).
            
        Example
        -------
        >>> gen = CodonGenerator()
        >>> cds = gen.generate(n=1, n_codons=50, encoding="string")[0]
        >>> protein = gen.translate(cds)
        """
        single = isinstance(sequences, str) or (
            isinstance(sequences, np.ndarray) and sequences.ndim == 1
        )
        
        if single:
            if isinstance(sequences, str):
                seqs = [sequences]
            else:
                seqs = [sequences]
        else:
            seqs = list(sequences)
        
        proteins = []
        
        for seq in seqs:
            # Convert to string if needed
            if isinstance(seq, np.ndarray):
                dna = ''.join(self.NUCLEOTIDES[idx] for idx in seq)
            else:
                dna = seq.upper()
            
            # Translate
            protein = []
            for i in range(reading_frame, len(dna) - 2, 3):
                codon = dna[i:i+3]
                if len(codon) == 3:
                    aa = GENETIC_CODE.get(codon, 'X')
                    protein.append(aa)
            
            proteins.append(''.join(protein))
        
        if single:
            return proteins[0]
        
        return proteins
    
    def is_valid_cds(
        self,
        sequence: Union[np.ndarray, str],
        require_start: bool = True,
        require_stop: bool = True
    ) -> bool:
        """
        Check if sequence is a valid coding sequence.
        
        Parameters
        ----------
        sequence : np.ndarray or str
            DNA sequence.
        require_start : bool
            Require ATG start codon.
        require_stop : bool
            Require stop codon at end.
            
        Returns
        -------
        bool
            True if valid CDS.
        """
        if isinstance(sequence, np.ndarray):
            dna = ''.join(self.NUCLEOTIDES[idx] for idx in sequence)
        else:
            dna = sequence.upper()
        
        # Length must be divisible by 3
        if len(dna) % 3 != 0:
            return False
        
        # Check start codon
        if require_start and not dna.startswith('ATG'):
            return False
        
        # Check stop codon
        if require_stop:
            last_codon = dna[-3:]
            if last_codon not in STOP_CODONS:
                return False
        
        # Check for internal stop codons
        for i in range(0, len(dna) - 3, 3):  # Exclude last codon
            codon = dna[i:i+3]
            if codon in STOP_CODONS:
                return False
        
        return True
    
    def get_gc_content(self, sequences: Union[np.ndarray, List[str]]) -> float:
        """Calculate GC content of sequences."""
        if isinstance(sequences, list):
            # String format
            total_gc = sum(seq.count('G') + seq.count('C') for seq in sequences)
            total_len = sum(len(seq) for seq in sequences)
            return total_gc / total_len if total_len > 0 else 0.0
        else:
            # Index format
            return np.mean((sequences == 1) | (sequences == 2))

