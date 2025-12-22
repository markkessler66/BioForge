"""
Rate heterogeneity models for realistic sequence evolution.

Implements among-site rate variation (ASRV) models commonly used
in phylogenetics:
- Discrete gamma (Γ) distribution
- Proportion of invariant sites (+I)  
- Combined Γ+I model
- Free rates model
- Codon models (dN/dS variation)
"""

import numpy as np
from typing import Optional, Tuple, Literal, Union
from dataclasses import dataclass
from scipy.stats import gamma as gamma_dist
from scipy.special import gammainc, gammaincinv


@dataclass
class SiteRates:
    """Container for site-specific evolutionary rates."""
    rates: np.ndarray           # Rate multiplier for each site
    categories: np.ndarray      # Category assignment (for discrete models)
    invariant_mask: np.ndarray  # Boolean mask for invariant sites


class GammaRates:
    """
    Discrete gamma model for among-site rate variation.
    
    Sites are assigned to K rate categories, with rates drawn from
    a discretized gamma distribution with shape=α and rate=α (mean=1).
    
    Lower α = more rate variation (heterogeneous)
    Higher α = less variation (approaches uniform)
    
    Example
    -------
    >>> rates = GammaRates(alpha=0.5, n_categories=4, seed=42)
    >>> site_rates = rates.get_site_rates(sequence_length=1000)
    >>> # Apply rates during evolution
    >>> for i, rate in enumerate(site_rates.rates):
    ...     effective_branch_length = branch_length * rate
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        n_categories: int = 4,
        discretization: Literal["mean", "median"] = "mean",
        seed: Optional[int] = None
    ):
        """
        Initialize gamma rate model.
        
        Parameters
        ----------
        alpha : float
            Shape parameter of gamma distribution. Lower = more heterogeneity.
            Common values: 0.5-2.0. Must be > 0.
        n_categories : int
            Number of discrete rate categories (typically 4-8).
        discretization : str
            How to compute representative rates:
            - "mean": Use mean of each category (Yang 1994)
            - "median": Use median of each category
        seed : int, optional
            Random seed.
        """
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if n_categories < 1:
            raise ValueError("n_categories must be >= 1")
            
        self.alpha = alpha
        self.n_categories = n_categories
        self.discretization = discretization
        self._rng = np.random.default_rng(seed)
        
        # Pre-compute category rates
        self._category_rates = self._compute_category_rates()
    
    def _compute_category_rates(self) -> np.ndarray:
        """Compute representative rate for each category."""
        n = self.n_categories
        alpha = self.alpha
        
        # Boundaries of equal-probability categories
        # Using quantiles of gamma distribution
        boundaries = np.array([gammaincinv(alpha, i / n) for i in range(n + 1)])
        
        if self.discretization == "mean":
            # Mean of each category (Yang 1994 formula)
            rates = np.zeros(n)
            for i in range(n):
                # Incomplete gamma function gives mean of truncated gamma
                lower = boundaries[i]
                upper = boundaries[i + 1]
                # Mean of gamma in interval [lower, upper]
                rates[i] = alpha * (gammainc(alpha + 1, upper) - gammainc(alpha + 1, lower)) / (1 / n)
        else:
            # Median of each category
            rates = np.array([
                gammaincinv(alpha, (2 * i + 1) / (2 * n)) 
                for i in range(n)
            ])
        
        # Normalize so mean rate = 1
        rates = rates / rates.mean()
        return rates
    
    @property
    def category_rates(self) -> np.ndarray:
        """Return the rate for each category."""
        return self._category_rates.copy()
    
    def get_site_rates(
        self,
        sequence_length: int,
        category_probs: Optional[np.ndarray] = None
    ) -> SiteRates:
        """
        Assign rate categories to each site.
        
        Parameters
        ----------
        sequence_length : int
            Number of sites.
        category_probs : array-like, optional
            Probability of each category. Default: equal probabilities.
            
        Returns
        -------
        SiteRates
            Container with rates array, category assignments, and invariant mask.
        """
        if category_probs is None:
            category_probs = np.ones(self.n_categories) / self.n_categories
        else:
            category_probs = np.array(category_probs)
            category_probs = category_probs / category_probs.sum()
        
        # Assign each site to a category
        categories = self._rng.choice(
            self.n_categories,
            size=sequence_length,
            p=category_probs
        ).astype(np.uint8)
        
        # Look up rates
        rates = self._category_rates[categories]
        
        return SiteRates(
            rates=rates.astype(np.float32),
            categories=categories,
            invariant_mask=np.zeros(sequence_length, dtype=bool)
        )


class InvariantSites:
    """
    Model for invariant (constant) sites.
    
    A proportion of sites are fixed and cannot change,
    regardless of branch length or substitution model.
    
    Example
    -------
    >>> inv = InvariantSites(proportion=0.2, seed=42)
    >>> site_rates = inv.get_site_rates(1000)
    >>> # Invariant sites have rate = 0
    """
    
    def __init__(
        self,
        proportion: float = 0.1,
        seed: Optional[int] = None
    ):
        """
        Initialize invariant sites model.
        
        Parameters
        ----------
        proportion : float
            Proportion of invariant sites (0 to 1).
        seed : int, optional
            Random seed.
        """
        if not 0 <= proportion < 1:
            raise ValueError("proportion must be in [0, 1)")
            
        self.proportion = proportion
        self._rng = np.random.default_rng(seed)
    
    def get_site_rates(self, sequence_length: int) -> SiteRates:
        """
        Determine which sites are invariant.
        
        Returns SiteRates with rate=0 for invariant sites, rate=1 otherwise.
        """
        invariant_mask = self._rng.random(sequence_length) < self.proportion
        rates = np.ones(sequence_length, dtype=np.float32)
        rates[invariant_mask] = 0.0
        
        return SiteRates(
            rates=rates,
            categories=np.zeros(sequence_length, dtype=np.uint8),
            invariant_mask=invariant_mask
        )


class GammaInvariant:
    """
    Combined Γ+I model: discrete gamma with invariant sites.
    
    The most commonly used rate heterogeneity model in phylogenetics.
    A proportion of sites are invariant; the rest follow gamma-distributed rates.
    
    Example
    -------
    >>> model = GammaInvariant(alpha=0.5, pinv=0.2, n_categories=4, seed=42)
    >>> rates = model.get_site_rates(1000)
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        pinv: float = 0.1,
        n_categories: int = 4,
        discretization: Literal["mean", "median"] = "mean",
        seed: Optional[int] = None
    ):
        """
        Initialize Γ+I model.
        
        Parameters
        ----------
        alpha : float
            Gamma shape parameter.
        pinv : float
            Proportion of invariant sites.
        n_categories : int
            Number of gamma categories.
        discretization : str
            Method for gamma discretization.
        seed : int, optional
            Random seed.
        """
        self.alpha = alpha
        self.pinv = pinv
        self.n_categories = n_categories
        
        self._rng = np.random.default_rng(seed)
        self._gamma = GammaRates(alpha, n_categories, discretization, seed)
        self._inv = InvariantSites(pinv, seed)
    
    @property  
    def category_rates(self) -> np.ndarray:
        """Return rates including invariant category (rate=0)."""
        return np.concatenate([[0.0], self._gamma.category_rates])
    
    def get_site_rates(self, sequence_length: int) -> SiteRates:
        """
        Assign rates combining invariant sites and gamma categories.
        
        Invariant sites get rate=0 and category=0.
        Variable sites get gamma rates and categories 1-K.
        """
        # First determine invariant sites
        inv_rates = self._inv.get_site_rates(sequence_length)
        invariant_mask = inv_rates.invariant_mask
        
        # Then assign gamma categories to variable sites
        gamma_rates = self._gamma.get_site_rates(sequence_length)
        
        # Combine
        rates = gamma_rates.rates.copy()
        rates[invariant_mask] = 0.0
        
        # Category 0 = invariant, categories 1-K = gamma
        categories = gamma_rates.categories + 1
        categories[invariant_mask] = 0
        
        # Scale variable rates so overall mean = 1
        # Mean = (1-pinv) * mean_gamma, should equal 1
        # So scale variable rates by 1/(1-pinv)
        if self.pinv < 1:
            rates[~invariant_mask] /= (1 - self.pinv)
        
        return SiteRates(
            rates=rates.astype(np.float32),
            categories=categories.astype(np.uint8),
            invariant_mask=invariant_mask
        )


class FreeRates:
    """
    Free rates model (FreeRate or +R model).
    
    Allows arbitrary rate categories with estimated rates and proportions,
    rather than constraining to gamma distribution. More flexible than
    discrete gamma but requires more parameters.
    
    Example
    -------
    >>> model = FreeRates(
    ...     rates=[0.1, 0.5, 1.0, 2.0, 4.0],
    ...     proportions=[0.2, 0.2, 0.3, 0.2, 0.1],
    ...     seed=42
    ... )
    """
    
    def __init__(
        self,
        rates: np.ndarray,
        proportions: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize free rates model.
        
        Parameters
        ----------
        rates : array-like
            Rate for each category.
        proportions : array-like, optional
            Proportion of sites in each category. Default: equal.
        seed : int, optional
            Random seed.
        """
        self._rates = np.array(rates, dtype=np.float32)
        n = len(self._rates)
        
        if proportions is None:
            self._proportions = np.ones(n) / n
        else:
            self._proportions = np.array(proportions, dtype=np.float32)
            self._proportions /= self._proportions.sum()
        
        if len(self._rates) != len(self._proportions):
            raise ValueError("rates and proportions must have same length")
        
        # Normalize rates so weighted mean = 1
        weighted_mean = np.sum(self._rates * self._proportions)
        self._rates /= weighted_mean
        
        self._rng = np.random.default_rng(seed)
    
    @property
    def n_categories(self) -> int:
        return len(self._rates)
    
    @property
    def category_rates(self) -> np.ndarray:
        return self._rates.copy()
    
    @property
    def category_proportions(self) -> np.ndarray:
        return self._proportions.copy()
    
    def get_site_rates(self, sequence_length: int) -> SiteRates:
        """Assign rate categories to sites."""
        categories = self._rng.choice(
            self.n_categories,
            size=sequence_length,
            p=self._proportions
        ).astype(np.uint8)
        
        rates = self._rates[categories]
        
        return SiteRates(
            rates=rates,
            categories=categories,
            invariant_mask=np.zeros(sequence_length, dtype=bool)
        )


class CodonRates:
    """
    Codon-based rate variation model (dN/dS or ω variation).
    
    Models selection pressure on protein-coding sequences:
    - ω < 1: Purifying selection (most common)
    - ω = 1: Neutral evolution
    - ω > 1: Positive selection
    
    Supports site-specific ω variation for detecting selection.
    
    Example
    -------
    >>> model = CodonRates(
    ...     omega_distribution="gamma",  # M5 model
    ...     mean_omega=0.2,
    ...     seed=42
    ... )
    >>> site_omegas = model.get_codon_rates(n_codons=100)
    """
    
    def __init__(
        self,
        omega_distribution: Literal["constant", "discrete", "gamma", "beta"] = "constant",
        mean_omega: float = 0.2,
        n_categories: int = 3,
        omega_categories: Optional[np.ndarray] = None,
        category_probs: Optional[np.ndarray] = None,
        beta_alpha: float = 0.5,
        beta_beta: float = 2.0,
        seed: Optional[int] = None
    ):
        """
        Initialize codon rates model.
        
        Parameters
        ----------
        omega_distribution : str
            Distribution of ω across sites:
            - "constant": All sites have same ω (M0 model)
            - "discrete": K discrete categories (M2, M3 models)
            - "gamma": Gamma-distributed ω (M5 model)
            - "beta": Beta-distributed ω (M7, M8 models)
        mean_omega : float
            Mean ω value (for constant/gamma).
        n_categories : int
            Number of categories for discrete models.
        omega_categories : array-like, optional
            Explicit ω values for discrete model.
        category_probs : array-like, optional
            Probabilities for discrete categories.
        beta_alpha, beta_beta : float
            Parameters for beta distribution.
        seed : int, optional
            Random seed.
        """
        self.omega_distribution = omega_distribution
        self.mean_omega = mean_omega
        self.n_categories = n_categories
        self.beta_alpha = beta_alpha
        self.beta_beta = beta_beta
        
        self._rng = np.random.default_rng(seed)
        
        # Set up discrete categories if provided
        if omega_categories is not None:
            self._omega_categories = np.array(omega_categories, dtype=np.float32)
        else:
            self._omega_categories = None
            
        if category_probs is not None:
            self._category_probs = np.array(category_probs, dtype=np.float32)
            self._category_probs /= self._category_probs.sum()
        else:
            self._category_probs = None
    
    def get_codon_rates(self, n_codons: int) -> np.ndarray:
        """
        Generate ω (dN/dS) values for each codon position.
        
        Parameters
        ----------
        n_codons : int
            Number of codons.
            
        Returns
        -------
        omegas : np.ndarray
            dN/dS ratio for each codon, shape (n_codons,).
        """
        if self.omega_distribution == "constant":
            return np.full(n_codons, self.mean_omega, dtype=np.float32)
        
        elif self.omega_distribution == "discrete":
            if self._omega_categories is not None:
                categories = self._omega_categories
                probs = self._category_probs if self._category_probs is not None \
                        else np.ones(len(categories)) / len(categories)
            else:
                # Default: purifying, neutral, positive selection
                categories = np.array([0.1, 1.0, 3.0])
                probs = np.array([0.7, 0.2, 0.1])
            
            cat_indices = self._rng.choice(len(categories), size=n_codons, p=probs)
            return categories[cat_indices].astype(np.float32)
        
        elif self.omega_distribution == "gamma":
            # Gamma with mean = mean_omega
            shape = 1.0  # Could be parameterized
            scale = self.mean_omega / shape
            return self._rng.gamma(shape, scale, size=n_codons).astype(np.float32)
        
        elif self.omega_distribution == "beta":
            # Beta distribution (bounded 0-1, then scaled)
            omegas = self._rng.beta(self.beta_alpha, self.beta_beta, size=n_codons)
            # Scale to have desired mean
            current_mean = self.beta_alpha / (self.beta_alpha + self.beta_beta)
            omegas = omegas * (self.mean_omega / current_mean)
            return omegas.astype(np.float32)
        
        else:
            raise ValueError(f"Unknown omega_distribution: {self.omega_distribution}")
    
    def classify_selection(self, omegas: np.ndarray) -> np.ndarray:
        """
        Classify sites by selection type.
        
        Returns
        -------
        selection : np.ndarray
            0 = purifying (ω < 0.9)
            1 = neutral (0.9 ≤ ω ≤ 1.1)
            2 = positive (ω > 1.1)
        """
        selection = np.ones(len(omegas), dtype=np.uint8)  # Default neutral
        selection[omegas < 0.9] = 0  # Purifying
        selection[omegas > 1.1] = 2  # Positive
        return selection

