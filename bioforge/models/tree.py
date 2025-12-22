"""
Phylogenetic tree generation for sequence simulation.

Generates random tree topologies with various distributions:
- Yule (pure birth) process
- Birth-death process
- Coalescent-based trees
- Caterpillar and balanced trees for testing
"""

import numpy as np
from typing import Optional, List, Dict, Tuple, Literal, Union
from dataclasses import dataclass, field


@dataclass
class TreeNode:
    """Node in a phylogenetic tree."""
    id: str
    parent: Optional["TreeNode"] = None
    children: List["TreeNode"] = field(default_factory=list)
    branch_length: float = 0.0
    time: float = 0.0  # Distance from root (height)
    is_leaf: bool = True
    label: Optional[str] = None  # For tip labels
    
    def add_child(self, child: "TreeNode") -> None:
        """Add a child node."""
        child.parent = self
        self.children.append(child)
        self.is_leaf = False
    
    def is_root(self) -> bool:
        """Check if this is the root node."""
        return self.parent is None
    
    def get_descendants(self) -> List["TreeNode"]:
        """Get all descendant nodes."""
        descendants = []
        for child in self.children:
            descendants.append(child)
            descendants.extend(child.get_descendants())
        return descendants
    
    def get_leaves(self) -> List["TreeNode"]:
        """Get all leaf nodes under this node."""
        if self.is_leaf:
            return [self]
        leaves = []
        for child in self.children:
            leaves.extend(child.get_leaves())
        return leaves
    
    def to_dict(self) -> Dict:
        """Convert to dictionary format for simulation."""
        return {
            "branch_length": self.branch_length,
            "children": [child.to_dict() for child in self.children]
        }
    
    def to_newick(self) -> str:
        """Convert to Newick format string."""
        if self.is_leaf:
            name = self.label if self.label else self.id
            return f"{name}:{self.branch_length:.6f}"
        
        children_str = ",".join(child.to_newick() for child in self.children)
        if self.is_root():
            return f"({children_str});"
        return f"({children_str}):{self.branch_length:.6f}"


@dataclass
class Tree:
    """Phylogenetic tree."""
    root: TreeNode
    n_tips: int = 0
    
    @property
    def nodes(self) -> List[TreeNode]:
        """Get all nodes in the tree."""
        return [self.root] + self.root.get_descendants()
    
    @property
    def leaves(self) -> List[TreeNode]:
        """Get all leaf nodes."""
        return self.root.get_leaves()
    
    @property
    def height(self) -> float:
        """Tree height (time from root to furthest leaf)."""
        return max(leaf.time for leaf in self.leaves)
    
    @property
    def total_branch_length(self) -> float:
        """Sum of all branch lengths."""
        return sum(node.branch_length for node in self.nodes if not node.is_root())
    
    def to_dict(self) -> Dict:
        """Convert to dictionary format for simulation."""
        return self.root.to_dict()
    
    def to_newick(self) -> str:
        """Convert to Newick format string."""
        return self.root.to_newick()
    
    def rescale(self, total_height: float) -> "Tree":
        """
        Rescale tree to have specified total height.
        
        Parameters
        ----------
        total_height : float
            Desired tree height.
            
        Returns
        -------
        Tree
            Rescaled tree (modifies in place and returns self).
        """
        current_height = self.height
        if current_height == 0:
            return self
        
        scale_factor = total_height / current_height
        
        for node in self.nodes:
            node.branch_length *= scale_factor
            node.time *= scale_factor
        
        return self
    
    def get_pairwise_distances(self) -> np.ndarray:
        """
        Get pairwise distances between all leaves.
        
        Returns
        -------
        distances : np.ndarray
            Distance matrix of shape (n_tips, n_tips).
        """
        leaves = self.leaves
        n = len(leaves)
        distances = np.zeros((n, n))
        
        # Simple O(n^2) algorithm using MRCA
        for i in range(n):
            for j in range(i + 1, n):
                # Find path length between leaves i and j
                dist = self._path_length(leaves[i], leaves[j])
                distances[i, j] = dist
                distances[j, i] = dist
        
        return distances
    
    def _path_length(self, node1: TreeNode, node2: TreeNode) -> float:
        """Calculate path length between two nodes."""
        # Get ancestors of both nodes
        ancestors1 = {}
        current = node1
        dist = 0
        while current is not None:
            ancestors1[id(current)] = dist
            dist += current.branch_length
            current = current.parent
        
        # Find MRCA and calculate total distance
        current = node2
        dist2 = 0
        while current is not None:
            if id(current) in ancestors1:
                return ancestors1[id(current)] + dist2
            dist2 += current.branch_length
            current = current.parent
        
        return float('inf')  # Should not happen for valid tree


class TreeGenerator:
    """
    Generate random phylogenetic tree topologies.
    
    Supports multiple tree generation models:
    - Yule (pure birth): Speciation only
    - Birth-death: Speciation and extinction
    - Coalescent: Population genetics model
    - Caterpillar: Maximally unbalanced (for testing)
    - Balanced: Maximally balanced (for testing)
    
    Example
    -------
    >>> gen = TreeGenerator(seed=42)
    >>> 
    >>> # Random tree under Yule process
    >>> tree = gen.yule(n_tips=10)
    >>> print(tree.to_newick())
    >>> 
    >>> # Use for sequence simulation
    >>> from bioforge.models import HKY85
    >>> model = HKY85(kappa=2.0)
    >>> sequences = model.simulate_along_tree(ancestor, tree.to_dict())
    """
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize tree generator.
        
        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility.
        """
        self._rng = np.random.default_rng(seed)
        self._next_id = 0
    
    def _new_id(self) -> str:
        """Generate unique node ID."""
        self._next_id += 1
        return f"node_{self._next_id}"
    
    def yule(
        self,
        n_tips: int,
        birth_rate: float = 1.0,
        root_age: Optional[float] = None
    ) -> Tree:
        """
        Generate tree under Yule (pure birth) process.
        
        Parameters
        ----------
        n_tips : int
            Number of tips (leaves).
        birth_rate : float
            Speciation rate.
        root_age : float, optional
            If provided, rescale tree to have this root age.
            
        Returns
        -------
        Tree
            Random Yule tree.
        """
        if n_tips < 2:
            raise ValueError("Need at least 2 tips")
        
        self._next_id = 0
        
        # Start with root and two children
        root = TreeNode(id=self._new_id(), time=0)
        
        # Initially, two lineages from root
        lineages = [
            TreeNode(id=f"tip_1", label=f"tip_1", time=0),
            TreeNode(id=f"tip_2", label=f"tip_2", time=0)
        ]
        root.add_child(lineages[0])
        root.add_child(lineages[1])
        
        current_time = 0
        tip_counter = 2
        
        # Yule process: at each step, one lineage splits
        while len(lineages) < n_tips:
            n_lineages = len(lineages)
            
            # Time to next speciation event (exponential)
            total_rate = birth_rate * n_lineages
            wait_time = self._rng.exponential(1.0 / total_rate)
            current_time += wait_time
            
            # Update all lineage times
            for lin in lineages:
                lin.time = current_time
            
            # Choose a random lineage to split
            split_idx = self._rng.integers(0, n_lineages)
            parent = lineages[split_idx]
            
            # Create internal node at current position
            internal = TreeNode(id=self._new_id(), time=current_time)
            
            # Original lineage becomes internal node
            internal.parent = parent.parent
            if parent.parent:
                idx = parent.parent.children.index(parent)
                parent.parent.children[idx] = internal
            internal.branch_length = parent.branch_length
            
            # Create two new tip children
            tip_counter += 1
            child1 = TreeNode(
                id=f"tip_{split_idx + 1}",
                label=f"tip_{split_idx + 1}",
                time=current_time
            )
            tip_counter += 1
            child2 = TreeNode(
                id=f"tip_{tip_counter}",
                label=f"tip_{tip_counter}",
                time=current_time
            )
            
            internal.add_child(child1)
            internal.add_child(child2)
            
            # Update lineages list
            lineages[split_idx] = child1
            lineages.append(child2)
        
        # Set branch lengths (difference in times to parent)
        self._set_branch_lengths_from_times(root)
        
        tree = Tree(root=root, n_tips=n_tips)
        
        if root_age is not None:
            tree.rescale(root_age)
        
        return tree
    
    def birth_death(
        self,
        n_tips: int,
        birth_rate: float = 1.0,
        death_rate: float = 0.5,
        root_age: Optional[float] = None,
        condition_on_survival: bool = True
    ) -> Tree:
        """
        Generate tree under birth-death process.
        
        Parameters
        ----------
        n_tips : int
            Number of tips.
        birth_rate : float
            Speciation rate.
        death_rate : float
            Extinction rate.
        root_age : float, optional
            If provided, rescale tree.
        condition_on_survival : bool
            Condition on tree surviving to present.
            
        Returns
        -------
        Tree
            Random birth-death tree.
        """
        if death_rate >= birth_rate and condition_on_survival:
            # With equal or higher death rate, tree unlikely to survive
            # Fall back to Yule-like behavior
            death_rate = birth_rate * 0.5
        
        max_attempts = 100
        
        for attempt in range(max_attempts):
            tree = self._simulate_birth_death(n_tips, birth_rate, death_rate)
            if tree is not None:
                if root_age is not None:
                    tree.rescale(root_age)
                return tree
        
        # If failed, fall back to Yule
        return self.yule(n_tips, birth_rate, root_age)
    
    def _simulate_birth_death(
        self,
        n_tips: int,
        birth_rate: float,
        death_rate: float
    ) -> Optional[Tree]:
        """Simulate birth-death tree (may return None if extinct)."""
        self._next_id = 0
        
        root = TreeNode(id=self._new_id(), time=0)
        
        # Active lineages (not yet extinct or speciated)
        lineages = [TreeNode(id=f"tip_1", label=f"tip_1", time=0)]
        extinct = []
        root.add_child(lineages[0])
        
        current_time = 0
        tip_counter = 1
        
        while len(lineages) < n_tips and len(lineages) > 0:
            n_lineages = len(lineages)
            
            total_rate = (birth_rate + death_rate) * n_lineages
            wait_time = self._rng.exponential(1.0 / total_rate)
            current_time += wait_time
            
            # Choose lineage and event type
            lineage_idx = self._rng.integers(0, n_lineages)
            
            if self._rng.random() < birth_rate / (birth_rate + death_rate):
                # Birth (speciation)
                parent = lineages[lineage_idx]
                
                internal = TreeNode(id=self._new_id(), time=current_time)
                internal.parent = parent.parent
                if parent.parent:
                    idx = parent.parent.children.index(parent)
                    parent.parent.children[idx] = internal
                internal.branch_length = current_time - (current_time - wait_time)
                
                tip_counter += 1
                child1 = TreeNode(
                    id=f"tip_{tip_counter}",
                    label=f"tip_{tip_counter}",
                    time=current_time
                )
                tip_counter += 1
                child2 = TreeNode(
                    id=f"tip_{tip_counter}",
                    label=f"tip_{tip_counter}",
                    time=current_time
                )
                
                internal.add_child(child1)
                internal.add_child(child2)
                
                lineages[lineage_idx] = child1
                lineages.append(child2)
            else:
                # Death (extinction)
                extinct.append(lineages.pop(lineage_idx))
        
        if len(lineages) == 0:
            return None  # Tree went extinct
        
        # Prune extinct lineages
        self._prune_extinct(root, set(id(l) for l in extinct))
        
        # Set branch lengths
        self._set_branch_lengths_from_times(root)
        
        return Tree(root=root, n_tips=len(root.get_leaves()))
    
    def _prune_extinct(self, node: TreeNode, extinct_ids: set) -> bool:
        """Remove extinct lineages from tree."""
        if node.is_leaf:
            return id(node) in extinct_ids
        
        # Recursively prune children
        children_to_remove = []
        for child in node.children:
            if self._prune_extinct(child, extinct_ids):
                children_to_remove.append(child)
        
        for child in children_to_remove:
            node.children.remove(child)
        
        # If only one child left, collapse node
        if len(node.children) == 1 and not node.is_root():
            child = node.children[0]
            child.branch_length += node.branch_length
            child.parent = node.parent
            if node.parent:
                idx = node.parent.children.index(node)
                node.parent.children[idx] = child
        
        return len(node.children) == 0
    
    def coalescent(
        self,
        n_tips: int,
        Ne: float = 10000,
        root_age: Optional[float] = None
    ) -> Tree:
        """
        Generate tree under the coalescent.
        
        Parameters
        ----------
        n_tips : int
            Number of tips (samples).
        Ne : float
            Effective population size.
        root_age : float, optional
            If provided, rescale tree.
            
        Returns
        -------
        Tree
            Random coalescent tree.
        """
        self._next_id = 0
        
        # Start with n tip lineages at time 0
        lineages = []
        for i in range(n_tips):
            lineages.append(TreeNode(
                id=f"tip_{i+1}",
                label=f"tip_{i+1}",
                time=0
            ))
        
        current_time = 0
        
        while len(lineages) > 1:
            n = len(lineages)
            
            # Rate of coalescence
            rate = n * (n - 1) / (4 * Ne)
            
            # Time to next coalescence
            wait_time = self._rng.exponential(1.0 / rate)
            current_time += wait_time
            
            # Choose two lineages to coalesce
            idx1, idx2 = self._rng.choice(n, size=2, replace=False)
            if idx1 > idx2:
                idx1, idx2 = idx2, idx1
            
            child1 = lineages[idx1]
            child2 = lineages[idx2]
            
            # Create parent node
            parent = TreeNode(id=self._new_id(), time=current_time)
            parent.add_child(child1)
            parent.add_child(child2)
            
            # Update branch lengths
            child1.branch_length = current_time - child1.time
            child2.branch_length = current_time - child2.time
            
            # Update lineages
            lineages = [l for i, l in enumerate(lineages) if i not in (idx1, idx2)]
            lineages.append(parent)
        
        root = lineages[0]
        tree = Tree(root=root, n_tips=n_tips)
        
        if root_age is not None:
            tree.rescale(root_age)
        
        return tree
    
    def caterpillar(
        self,
        n_tips: int,
        total_height: float = 1.0
    ) -> Tree:
        """
        Generate caterpillar (maximally unbalanced) tree.
        
        Useful for testing edge cases.
        
        Parameters
        ----------
        n_tips : int
            Number of tips.
        total_height : float
            Tree height.
        """
        self._next_id = 0
        
        # Equal spacing between nodes
        step = total_height / (n_tips - 1)
        
        root = TreeNode(id=self._new_id(), time=0)
        
        current = root
        for i in range(n_tips - 1):
            # Add tip at current level
            tip = TreeNode(
                id=f"tip_{i+1}",
                label=f"tip_{i+1}",
                time=i * step,
                branch_length=step if i > 0 else 0
            )
            current.add_child(tip)
            
            if i < n_tips - 2:
                # Add internal node for next level
                internal = TreeNode(
                    id=self._new_id(),
                    time=(i + 1) * step,
                    branch_length=step
                )
                current.add_child(internal)
                current = internal
        
        # Final tip
        tip = TreeNode(
            id=f"tip_{n_tips}",
            label=f"tip_{n_tips}",
            time=total_height,
            branch_length=step
        )
        current.add_child(tip)
        
        # Fix branch lengths for tips to reach tree height
        for leaf in root.get_leaves():
            leaf.branch_length = total_height - leaf.time + leaf.branch_length
            leaf.time = total_height
        
        return Tree(root=root, n_tips=n_tips)
    
    def balanced(
        self,
        n_tips: int,
        total_height: float = 1.0
    ) -> Tree:
        """
        Generate balanced tree.
        
        Useful for testing. Number of tips must be a power of 2.
        
        Parameters
        ----------
        n_tips : int
            Number of tips (must be power of 2).
        total_height : float
            Tree height.
        """
        # Find nearest power of 2
        levels = int(np.log2(n_tips))
        actual_tips = 2 ** levels
        
        if actual_tips != n_tips:
            raise ValueError(f"n_tips must be power of 2, got {n_tips}")
        
        self._next_id = 0
        
        def build_balanced(depth: int, current_time: float, step: float) -> TreeNode:
            if depth == 0:
                # Leaf node
                self._next_id += 1
                return TreeNode(
                    id=f"tip_{self._next_id}",
                    label=f"tip_{self._next_id}",
                    time=total_height,
                    branch_length=step
                )
            else:
                # Internal node
                node = TreeNode(
                    id=self._new_id(),
                    time=current_time,
                    branch_length=step if current_time > 0 else 0
                )
                
                left = build_balanced(depth - 1, current_time + step, step)
                right = build_balanced(depth - 1, current_time + step, step)
                
                node.add_child(left)
                node.add_child(right)
                
                return node
        
        step = total_height / levels
        root = build_balanced(levels, 0, step)
        
        return Tree(root=root, n_tips=n_tips)
    
    def random_topology(
        self,
        n_tips: int,
        branch_length_distribution: Literal["uniform", "exponential"] = "exponential",
        mean_branch_length: float = 0.1
    ) -> Tree:
        """
        Generate random tree topology with random branch lengths.
        
        Uses random joining algorithm (equivalent to Yule shape distribution).
        
        Parameters
        ----------
        n_tips : int
            Number of tips.
        branch_length_distribution : str
            "uniform" or "exponential".
        mean_branch_length : float
            Mean branch length.
            
        Returns
        -------
        Tree
            Random tree.
        """
        self._next_id = 0
        
        # Start with n tips
        nodes = []
        for i in range(n_tips):
            nodes.append(TreeNode(
                id=f"tip_{i+1}",
                label=f"tip_{i+1}",
                time=0
            ))
        
        # Randomly join until one node remains
        while len(nodes) > 1:
            # Choose two nodes to join
            idx1, idx2 = self._rng.choice(len(nodes), size=2, replace=False)
            if idx1 > idx2:
                idx1, idx2 = idx2, idx1
            
            node1 = nodes[idx1]
            node2 = nodes[idx2]
            
            # Assign branch lengths
            if branch_length_distribution == "exponential":
                node1.branch_length = self._rng.exponential(mean_branch_length)
                node2.branch_length = self._rng.exponential(mean_branch_length)
            else:
                node1.branch_length = self._rng.uniform(0, 2 * mean_branch_length)
                node2.branch_length = self._rng.uniform(0, 2 * mean_branch_length)
            
            # Create parent
            parent = TreeNode(id=self._new_id())
            parent.add_child(node1)
            parent.add_child(node2)
            
            # Update node list
            nodes = [n for i, n in enumerate(nodes) if i not in (idx1, idx2)]
            nodes.append(parent)
        
        # Recalculate times from branch lengths
        self._set_times_from_branch_lengths(nodes[0], 0)
        
        return Tree(root=nodes[0], n_tips=n_tips)
    
    def _set_branch_lengths_from_times(self, node: TreeNode) -> None:
        """Set branch lengths based on node times."""
        for child in node.children:
            child.branch_length = child.time - node.time
            self._set_branch_lengths_from_times(child)
    
    def _set_times_from_branch_lengths(self, node: TreeNode, parent_time: float) -> None:
        """Set node times based on branch lengths."""
        node.time = parent_time + node.branch_length
        for child in node.children:
            self._set_times_from_branch_lengths(child, node.time)

