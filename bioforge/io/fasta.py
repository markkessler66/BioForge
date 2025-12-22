"""
FASTA/FASTQ file I/O utilities.
"""

import numpy as np
from pathlib import Path
from typing import Union, List, Optional, Iterator, Tuple
import gzip

# Use fixed-length unicode dtype for memory efficiency
NUCLEOTIDES = np.array(['A', 'C', 'G', 'T'], dtype='U1')
# Use tuple for immutable static data
AMINO_ACIDS = tuple("ARNDCQEGHILKMFPSTWYV")

# Phred+33 quality encoding (Illumina 1.8+)
PHRED_OFFSET = 33


def write_fasta(
    sequences: Union[np.ndarray, List[str]],
    filepath: Union[str, Path],
    ids: Optional[List[str]] = None,
    descriptions: Optional[List[str]] = None,
    sequence_type: str = "dna",
    line_width: int = 80,
    compress: bool = False
) -> None:
    """
    Write sequences to FASTA format.
    
    Parameters
    ----------
    sequences : array or list
        Sequences as index array (n, length) or list of strings.
    filepath : str or Path
        Output file path.
    ids : list of str, optional
        Sequence identifiers. Auto-generated if not provided.
    descriptions : list of str, optional
        Sequence descriptions for FASTA headers.
    sequence_type : str
        "dna" or "protein" (for index decoding).
    line_width : int
        Characters per line in output.
    compress : bool
        Write gzipped output.
    """
    filepath = Path(filepath)
    
    # Convert index encoding to strings if needed
    if isinstance(sequences, np.ndarray) and sequences.dtype in [np.int32, np.int64, np.uint8]:
        alphabet = NUCLEOTIDES if sequence_type == "dna" else np.array(AMINO_ACIDS)
        sequences = [''.join(alphabet[idx] for idx in seq) for seq in sequences]
    
    n_seqs = len(sequences)
    
    if ids is None:
        ids = [f"seq_{i:06d}" for i in range(n_seqs)]
    
    if descriptions is None:
        descriptions = [""] * n_seqs
    
    opener = gzip.open if compress else open
    mode = "wt" if compress else "w"
    
    with opener(filepath, mode) as f:
        for seq_id, desc, seq in zip(ids, descriptions, sequences):
            header = f">{seq_id}"
            if desc:
                header += f" {desc}"
            f.write(header + "\n")
            
            # Write sequence in chunks
            for i in range(0, len(seq), line_width):
                f.write(seq[i:i + line_width] + "\n")


def read_fasta(
    filepath: Union[str, Path],
    encoding: str = "string",
    sequence_type: str = "dna"
) -> Union[List[str], np.ndarray, dict]:
    """
    Read sequences from FASTA format.
    
    Parameters
    ----------
    filepath : str or Path
        Input file path (.fa, .fasta, .fa.gz, .fasta.gz).
    encoding : str
        Output format: "string", "index", or "dict" (includes headers).
    sequence_type : str
        "dna" or "protein" (for index encoding).
        
    Returns
    -------
    sequences : list, array, or dict
        Parsed sequences in requested format.
    """
    filepath = Path(filepath)
    
    opener = gzip.open if filepath.suffix == '.gz' else open
    mode = "rt" if filepath.suffix == '.gz' else "r"
    
    sequences = []
    headers = []
    current_seq = []
    current_header = None
    
    with opener(filepath, mode) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_header is not None:
                    sequences.append("".join(current_seq))
                    headers.append(current_header)
                current_header = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        
        # Don't forget last sequence
        if current_header is not None:
            sequences.append("".join(current_seq))
            headers.append(current_header)
    
    if encoding == "dict":
        return {h: s for h, s in zip(headers, sequences)}
    elif encoding == "index":
        if sequence_type == "dna":
            mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'a': 0, 'c': 1, 'g': 2, 't': 3}
        else:
            mapping = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
        
        max_len = max(len(s) for s in sequences)
        arr = np.zeros((len(sequences), max_len), dtype=np.uint8)
        
        for i, seq in enumerate(sequences):
            for j, base in enumerate(seq):
                if base in mapping:
                    arr[i, j] = mapping[base]
        
        return arr
    
    return sequences


def iter_fasta(
    filepath: Union[str, Path],
    batch_size: int = 1000
) -> Iterator[tuple]:
    """
    Iterate over FASTA file in batches (memory efficient).
    
    Parameters
    ----------
    filepath : str or Path
        Input FASTA file.
    batch_size : int
        Number of sequences per batch.
        
    Yields
    ------
    headers : list
        Batch of sequence headers.
    sequences : list
        Batch of sequences.
    """
    filepath = Path(filepath)
    opener = gzip.open if filepath.suffix == '.gz' else open
    mode = "rt" if filepath.suffix == '.gz' else "r"
    
    headers = []
    sequences = []
    current_seq = []
    current_header = None
    
    with opener(filepath, mode) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_header is not None:
                    headers.append(current_header)
                    sequences.append("".join(current_seq))
                    
                    if len(sequences) >= batch_size:
                        yield headers, sequences
                        headers = []
                        sequences = []
                
                current_header = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        
        # Last sequence
        if current_header is not None:
            headers.append(current_header)
            sequences.append("".join(current_seq))
        
        if sequences:
            yield headers, sequences


def write_fastq(
    sequences: Union[np.ndarray, List[str]],
    filepath: Union[str, Path],
    quality_scores: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
    ids: Optional[List[str]] = None,
    descriptions: Optional[List[str]] = None,
    sequence_type: str = "dna",
    default_quality: int = 30,
    compress: bool = False
) -> None:
    """
    Write sequences to FASTQ format with quality scores.
    
    Parameters
    ----------
    sequences : array or list
        Sequences as index array (n, length) or list of strings.
    filepath : str or Path
        Output file path.
    quality_scores : array or list, optional
        Phred quality scores (0-42). Can be:
        - 2D array (n, length) with per-base scores
        - List of 1D arrays for variable-length sequences
        - None to use default_quality for all bases
    ids : list of str, optional
        Sequence identifiers. Auto-generated if not provided.
    descriptions : list of str, optional
        Sequence descriptions for headers.
    sequence_type : str
        "dna" or "protein" (for index decoding).
    default_quality : int
        Default Phred score if quality_scores not provided.
    compress : bool
        Write gzipped output (.fastq.gz).
        
    Example
    -------
    >>> from bioforge import DNAGenerator
    >>> from bioforge.io import write_fastq
    >>> 
    >>> gen = DNAGenerator(seed=42)
    >>> seqs = gen.generate(n=100, length=150, encoding="index")
    >>> 
    >>> # With uniform quality
    >>> write_fastq(seqs, "reads.fastq", default_quality=35)
    >>> 
    >>> # With per-base quality scores
    >>> qualities = np.random.randint(20, 40, size=seqs.shape)
    >>> write_fastq(seqs, "reads.fastq", quality_scores=qualities)
    """
    filepath = Path(filepath)
    
    # Convert index encoding to strings if needed
    if isinstance(sequences, np.ndarray) and sequences.dtype in [np.int32, np.int64, np.uint8]:
        alphabet = NUCLEOTIDES if sequence_type == "dna" else np.array(AMINO_ACIDS)
        sequences = [''.join(alphabet[idx] for idx in seq) for seq in sequences]
    
    n_seqs = len(sequences)
    
    if ids is None:
        ids = [f"seq_{i:06d}" for i in range(n_seqs)]
    
    if descriptions is None:
        descriptions = [""] * n_seqs
    
    # Handle quality scores
    if quality_scores is None:
        # Generate default quality for each sequence
        quality_scores = [np.full(len(seq), default_quality, dtype=np.uint8) 
                         for seq in sequences]
    elif isinstance(quality_scores, np.ndarray) and quality_scores.ndim == 2:
        # Convert 2D array to list of arrays
        quality_scores = [quality_scores[i] for i in range(len(quality_scores))]
    
    opener = gzip.open if compress else open
    mode = "wt" if compress else "w"
    
    with opener(filepath, mode) as f:
        for i, (seq_id, desc, seq) in enumerate(zip(ids, descriptions, sequences)):
            # Header line (@ prefix)
            header = f"@{seq_id}"
            if desc:
                header += f" {desc}"
            f.write(header + "\n")
            
            # Sequence line
            f.write(seq + "\n")
            
            # Plus line (separator)
            f.write("+\n")
            
            # Quality line (Phred+33 encoded)
            qual = quality_scores[i] if i < len(quality_scores) else np.full(len(seq), default_quality)
            qual_str = ''.join(chr(min(q, 42) + PHRED_OFFSET) for q in qual)
            f.write(qual_str + "\n")


def read_fastq(
    filepath: Union[str, Path],
    encoding: str = "string",
    sequence_type: str = "dna",
    return_quality: bool = False
) -> Union[List[str], np.ndarray, Tuple]:
    """
    Read sequences from FASTQ format.
    
    Parameters
    ----------
    filepath : str or Path
        Input file path (.fq, .fastq, .fq.gz, .fastq.gz).
    encoding : str
        Output format: "string", "index", or "dict" (includes headers).
    sequence_type : str
        "dna" or "protein" (for index encoding).
    return_quality : bool
        Also return quality scores as numpy array.
        
    Returns
    -------
    sequences : list, array, or dict
        Parsed sequences in requested format.
    quality : np.ndarray or list, optional
        Quality scores if return_quality=True.
        
    Example
    -------
    >>> seqs, qualities = read_fastq("reads.fastq", return_quality=True)
    >>> print(seqs[0])
    >>> print(qualities[0].mean())  # Average quality of first read
    """
    filepath = Path(filepath)
    
    is_gzipped = filepath.suffix == '.gz' or str(filepath).endswith('.fastq.gz') or str(filepath).endswith('.fq.gz')
    opener = gzip.open if is_gzipped else open
    mode = "rt" if is_gzipped else "r"
    
    sequences = []
    headers = []
    qualities = []
    
    with opener(filepath, mode) as f:
        while True:
            # Read 4 lines at a time (FASTQ format)
            header = f.readline().strip()
            if not header:
                break
            
            if not header.startswith('@'):
                raise ValueError(f"Invalid FASTQ: expected @ at line start, got: {header[:20]}")
            
            seq = f.readline().strip()
            plus = f.readline().strip()
            qual = f.readline().strip()
            
            if not plus.startswith('+'):
                raise ValueError(f"Invalid FASTQ: expected + at line start, got: {plus[:20]}")
            
            headers.append(header[1:])  # Remove @
            sequences.append(seq)
            
            # Decode quality scores (Phred+33)
            qual_scores = np.array([ord(c) - PHRED_OFFSET for c in qual], dtype=np.uint8)
            qualities.append(qual_scores)
    
    # Convert to requested format
    if encoding == "dict":
        result = {h: s for h, s in zip(headers, sequences)}
        if return_quality:
            qual_dict = {h: q for h, q in zip(headers, qualities)}
            return result, qual_dict
        return result
    
    elif encoding == "index":
        if sequence_type == "dna":
            mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'a': 0, 'c': 1, 'g': 2, 't': 3, 'N': 0, 'n': 0}
        else:
            mapping = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
        
        # Check if all same length
        lengths = [len(s) for s in sequences]
        if len(set(lengths)) == 1:
            arr = np.zeros((len(sequences), lengths[0]), dtype=np.uint8)
            for i, seq in enumerate(sequences):
                for j, base in enumerate(seq):
                    arr[i, j] = mapping.get(base, 0)
            
            if return_quality:
                qual_arr = np.stack(qualities)
                return arr, qual_arr
            return arr
        else:
            # Variable length - return list
            result = []
            for seq in sequences:
                arr = np.array([mapping.get(b, 0) for b in seq], dtype=np.uint8)
                result.append(arr)
            
            if return_quality:
                return result, qualities
            return result
    
    # Default: string
    if return_quality:
        return sequences, qualities
    return sequences


def iter_fastq(
    filepath: Union[str, Path],
    batch_size: int = 1000,
    return_quality: bool = True
) -> Iterator[Tuple]:
    """
    Iterate over FASTQ file in batches (memory efficient).
    
    Parameters
    ----------
    filepath : str or Path
        Input FASTQ file.
    batch_size : int
        Number of sequences per batch.
    return_quality : bool
        Include quality scores in output.
        
    Yields
    ------
    headers : list
        Batch of sequence headers.
    sequences : list
        Batch of sequences.
    qualities : list, optional
        Batch of quality score arrays (if return_quality=True).
    """
    filepath = Path(filepath)
    is_gzipped = filepath.suffix == '.gz'
    opener = gzip.open if is_gzipped else open
    mode = "rt" if is_gzipped else "r"
    
    headers = []
    sequences = []
    qualities = []
    
    with opener(filepath, mode) as f:
        while True:
            header = f.readline().strip()
            if not header:
                break
            
            seq = f.readline().strip()
            plus = f.readline().strip()
            qual = f.readline().strip()
            
            headers.append(header[1:] if header.startswith('@') else header)
            sequences.append(seq)
            
            qual_scores = np.array([ord(c) - PHRED_OFFSET for c in qual], dtype=np.uint8)
            qualities.append(qual_scores)
            
            if len(sequences) >= batch_size:
                if return_quality:
                    yield headers, sequences, qualities
                else:
                    yield headers, sequences
                headers = []
                sequences = []
                qualities = []
        
        # Yield remaining
        if sequences:
            if return_quality:
                yield headers, sequences, qualities
            else:
                yield headers, sequences


def generate_quality_scores(
    n_sequences: int,
    length: int,
    mean_quality: float = 30.0,
    std_quality: float = 5.0,
    position_decay: float = 0.1,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate realistic Phred quality scores.
    
    Simulates quality degradation toward 3' end typical of Illumina reads.
    
    Parameters
    ----------
    n_sequences : int
        Number of sequences.
    length : int
        Sequence length.
    mean_quality : float
        Mean Phred score.
    std_quality : float
        Standard deviation of quality.
    position_decay : float
        Quality drop per position (fraction of mean per 100bp).
    seed : int, optional
        Random seed.
        
    Returns
    -------
    quality : np.ndarray
        Quality scores of shape (n_sequences, length).
        
    Example
    -------
    >>> qualities = generate_quality_scores(1000, 150, mean_quality=35)
    >>> print(qualities.shape)  # (1000, 150)
    >>> print(qualities.mean())  # ~35
    """
    rng = np.random.default_rng(seed)
    
    # Base quality
    quality = rng.normal(mean_quality, std_quality, size=(n_sequences, length))
    
    # Position-dependent decay
    if position_decay > 0:
        positions = np.arange(length) / 100.0  # Normalize by 100bp
        decay = positions * position_decay * mean_quality
        quality -= decay[np.newaxis, :]
    
    # Clamp to valid range
    quality = np.clip(quality, 0, 42).astype(np.uint8)
    
    return quality
