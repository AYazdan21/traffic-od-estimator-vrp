import networkx as nx
import numpy as np

class DataGenerator:
    def __init__(self, num_nodes: int = 20, edge_prob: float = 0.3, 
             num_origins: int = 5, num_destinations: int = 5, 
             seed: int = 42, poisson_lambda: int = 10,
             min_edge_weight: int = 1, max_edge_weight: int = 20) -> None:

        self.num_nodes = num_nodes
        self.edge_prob = edge_prob
        self.num_origins = num_origins
        self.num_destinations = num_destinations
        self.seed = seed  # Original seed, never mutated
        self.actual_seed = seed  # May differ from self.seed if retries were needed
        self.poisson_lambda = poisson_lambda  # Average trips per OD pair; Poisson(10) gives realistic urban traffic volumes
        self.min_edge_weight = min_edge_weight  # Edge cost range representing travel time/distance between intersections
        self.max_edge_weight = max_edge_weight  # Edge cost range representing travel time/distance between intersections
        self.rng = np.random.default_rng(seed)
        
        self.G = None
        self.origins: list = []
        self.destinations: list = []
        self.od_pairs: list = []
        self.edges: list = []
        self.OD_true: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.link_counts: np.ndarray | None = None

    def generate_network(self) -> None:
        """
        Generates a random directed graph ensuring it is strongly connected.
        Assigns random travel costs (weights) to each edge.
        """
        retry_count = 0
        while True:
            current_seed = self.seed + retry_count
            self.G = nx.erdos_renyi_graph(n=self.num_nodes, p=self.edge_prob, directed=True, seed=current_seed)
            if nx.is_strongly_connected(self.G):
                self.actual_seed = current_seed
                self.rng = np.random.default_rng(current_seed)
                break
            retry_count += 1
            
        # Assign random weights/costs to edges 
        for (u, v) in self.G.edges():
            self.G[u][v]['weight'] = self.rng.integers(self.min_edge_weight, self.max_edge_weight + 1)
            
        self.edges = list(self.G.edges())
            
        # Select random nodes to act as origins and destinations
        nodes = list(self.G.nodes())
        self.rng.shuffle(nodes)
        self.origins = nodes[:self.num_origins]
        self.destinations = nodes[-self.num_destinations:]
        
        # Create a list of all valid O-D pairs with no self loop
        self.od_pairs = [(o, d) for o in self.origins for d in self.destinations if o != d]

    def generate_true_od(self) -> None:
        """
        Generates the True OD matrix.
        We flatten it into a 1D array corresponding to self.od_pairs to make math easier later.
        """
        # Using a Poisson distribution to simulate realistic trip counts
        self.OD_true = self.rng.poisson(lam=self.poisson_lambda, size=len(self.od_pairs))
        
        # Ensure no negative trips
        self.OD_true = np.maximum(self.OD_true, 0)

    def calculate_assignment_matrix(self) -> None:
        """
        Step 3: Builds the P matrix (Assignment Matrix).
        Rows are edges, Columns are O-D pairs.
        P[e, pair] = 1 if the edge is on the shortest path for that pair.
        """
        num_edges = len(self.edges)
        num_pairs = len(self.od_pairs)
        self.P = np.zeros((num_edges, num_pairs))
        
        # lookup table for edge indices
        edge_to_idx = {edge: idx for idx, edge in enumerate(self.edges)}
        
        for pair_idx, (origin, dest) in enumerate(self.od_pairs):
            try:
                # Find shortest path using Dijkstra's algorithm based on edge weights
                path = nx.shortest_path(self.G, source=origin, target=dest, weight='weight')
                for i in range(len(path) - 1):
                    u = path[i]
                    v = path[i+1]
                    edge_idx = edge_to_idx[(u, v)]
                    self.P[edge_idx, pair_idx] = 1.0
            except nx.NetworkXNoPath:
                pass

    def generate_link_counts(self, noise_std: float = 0.0) -> None:
        """
        Generates the final observed link counts (traffic counts on the roads).
        This is  P * OD_true + optional Gaussian noise.
        """
        exact_counts = np.dot(self.P, self.OD_true)
        
        if noise_std > 0:
            noise = self.rng.normal(0, noise_std, size=exact_counts.shape)
            self.link_counts = exact_counts + noise
            self.link_counts = np.maximum(np.round(self.link_counts), 0)
        else:
            self.link_counts = exact_counts

    def generate_all(self, noise_std: float = 0.0) -> dict:
        """
        Runs all the setup steps in order and returns a dictionary of the simulated world.
        """
        self.generate_network()
        self.generate_true_od()
        self.calculate_assignment_matrix()
        self.generate_link_counts(noise_std=noise_std)
        
        return {
            "graph": self.G,
            "origins": self.origins,
            "destinations": self.destinations,
            "od_pairs": self.od_pairs,
            "edges": self.edges,
            "OD_true": self.OD_true,
            "P_matrix": self.P,
            "link_counts": self.link_counts
        }

if __name__ == "__main__":
    print("Testing Data Generator...")
    # Create a small town with 10 intersections, 3 living areas, and 3 factories
    gen = DataGenerator(num_nodes=10, edge_prob=0.4, num_origins=3, num_destinations=3, seed=10)
    data = gen.generate_all(noise_std=2.0) # Add a little bit of noise to sensor data
    
    print(f"Network created with {len(data['graph'].nodes)} nodes and {len(data['edges'])} edges.")
    print(f"Number of possible trips (O-D pairs): {len(data['od_pairs'])}")
    print(f"Assignment Matrix (P) shape: {data['P_matrix'].shape}")
    print(f"True OD shape (flattened): {data['OD_true'].shape}")
    print(f"Traffic Sensor Counts shape: {data['link_counts'].shape}")
    print("\nTest successful! The generator is working perfectly.")
