from bioforge.io.fasta import (
    write_fasta,
    read_fasta,
    iter_fasta,
    write_fastq,
    read_fastq,
    iter_fastq,
    generate_quality_scores,
)
from bioforge.io.ml_formats import (
    to_hdf5,
    load_hdf5,
    to_numpy,
    to_torch_dataset,
    SequenceDataset,
)

__all__ = [
    # FASTA
    "write_fasta",
    "read_fasta",
    "iter_fasta",
    # FASTQ
    "write_fastq",
    "read_fastq",
    "iter_fastq",
    "generate_quality_scores",
    # ML formats
    "to_hdf5",
    "load_hdf5",
    "to_numpy",
    "to_torch_dataset",
    "SequenceDataset",
]
