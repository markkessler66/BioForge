"""
FASTA/FASTQ file I/O utilities.
"""

import numpy as np
from pathlib import Path
from typing import Union, List, Optional, Iterator
import gzip

NUCLEOTIDES = np.array(['A', 'C', 'G', 'T'])
AMINO_ACIDS = list("ARNDCQEGHILKMFPSTWYV")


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
