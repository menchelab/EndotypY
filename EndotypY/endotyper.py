from .import_export import read_network_from_file, load_seed_set_from_file
from .prepare_rwr import prep_rwr
from .rwr import rwr, extract_connected_module, rwr_from_individual_genes
from .null_model import disease_module_null_model
from .seed_clusters import run_seed_clustering
from .expansion import calculate_top_genes, get_module_neighborhood_terms_dict
from .utils import download_enrichr_library
from .kl_clustering import compute_feature_matrix, kl_clustering_endotypes
from .visualization import  plot_multiple_endotypes, plot_endotype_grid
from .metagraph_visualization import plot_endotypes_metagraph

from typing import Literal
from collections import defaultdict as dd
class Endotyper:
    """
    Endotyper class for endotyping analysis.

    This class provides methods to perform endotyping analysis using a random walk approach.
    It includes methods for reading networks, preparing the random walk matrix, and performing the endotyping analysis.

    Attributes:
    ----------
    network_file : str | Path
        The path to the input network file.
    r : float
        The damping factor for the random walk.
    """

    def __init__(self):
        self.network = None
        self.seeds = None
        self.rwr_matrix = None
        self.scaling_matrix = None
        self.idx_ensembl = None
        self.disease_module = None
        self.connected_subgraph = None
        self.seed_clustering_neighborhoods = None
        self.seed_clusters = None
        self.expanded_neighborhoods = None
        self.neighborhood_annotation = None
        self.feature_matrix = None
        self.endotypes = None

    def import_network(self, network_file:str):
        """Imports a network from a file.

            Args:
                network_file (str): Path to the network file.  Supported formats are:
                -'.txt' or '.tsv' or '.csv' with two columns representing edges, tab-separated.

            Returns:
                self: The Endotyper object.

            Notes:
                - Lines that start with '#' will be ignored.
                - Self-loops are eliminated in the last filtering step
            """
        self.network = read_network_from_file(network_file)
        print("network imported successfully")
        print(f"> Network contains {self.network.number_of_nodes()} nodes and {self.network.number_of_edges()} edges")
        return self

    def import_seeds(self, seeds_file:str):
        """Imports seeds from a file and sets them as the seeds for the object.

        Args:
            seeds_file (str): The path to the seeds file.

        Returns:
            self: The Endotyper object.

        Notes:
            - The seeds file should contain a list of seed genes, one per line.
            - Alternative formats for the seeds file is tab separated entries on first line of file.
        """
        self.seeds = load_seed_set_from_file(seeds_file)
        print("seeds imported successfully")
        return self
        

    def prepare_rwr(self, r=0.8):
        """Prepares the Random Walk with Restart (RWR) matrix.

            This function computes the RWR matrix based on the network and restart probability,
            using the formula (I-r*M)^-1 where M is
            the column-wise normalized Markov matrix according to M = A D^{-1}.

            To provide the option of scaling the visiting probabilities, a scaling matrix is also created,
            which is the diagonal matrix of the inverse degree of the nodes in graph G.

            Args:
                r (float, optional): Damping factor/restart probability. Defaults to 0.8.

            Returns:
                self: Returns the Endotyper object with the RWR matrix, scaling matrix,
                      and index to ensembl mapping stored as attributes.
            """
        print("Preparing RWR...")

        # Add check to eliminate seeds that are not present in network
        not_present = [seed for seed in self.seeds if seed not in self.network.nodes()]
        if len(not_present) > 0:
            self.seeds = [seed for seed in self.seeds if seed in self.network.nodes()]
            print(f"Warning: The following seed genes are not present in the network and will be ignored: ")
            print(not_present)

        (self.rwr_matrix,
         self.scaling_matrix,
         self.idx_ensembl) = prep_rwr(self.network, r)
        print("RWR matrix prepared successfully")
        return self


    def explore_seed_clusters(self, scaling=True, k=200):
        """Clusters seed genes to identify distinct functional groups.

        This method uses the `run_seed_clustering` function to group the seed genes.
        This involves testing various neighborhood sizes (`k`) to find an optimal
        clustering, where clusters are determined by the overlap in their
        RWR-defined network neighborhoods. The process is visualized in a plot
        showing how the number of clusters changes with neighborhood size.
        If seeds are distant in the network, they may not cluster together and thus should
        be used in separate endotyping analyses. This method can help identify such cases.

        Args:
            scaling (bool, optional):
                Whether to apply degree-based scaling during the RWR calculations.
                Defaults to True.
            k (int, optional):
                The maximum neighborhood size to test for clustering. This defines
                the upper limit for the range of `k` values evaluated.
                Defaults to 200.

        Returns:
            dict:
                A dictionary where keys are cluster identifiers (e.g.,
                'cluster_seed_1') and values are the lists of seed genes
                belonging to each cluster. The identified clusters are also
                stored in the `self.seed_clusters` attribute.
        """
        # RUN RWR FOR EACH SEED GENE and save to not recompute if not needed
        
        if self.seed_clustering_neighborhoods is None:
            self.seed_clustering_neighborhoods = rwr_from_individual_genes(
                seed_genes = self.seeds,
                G = self.network,
                scaling=scaling, 
                rwr_matrix=self.rwr_matrix,
                scaling_matrix=self.scaling_matrix, 
                d_idx_ensembl=self.idx_ensembl)

        self.seed_clusters = run_seed_clustering(self.network, 
                        self.seeds,
                        self.seed_clustering_neighborhoods,
                        k_max=k)

        print(f"{len(self.seed_clusters)} Seed clusters identified")
        return self.seed_clusters


    def extract_disease_module(self, seed_cluster_id:int = None, scaling=True, k=200):
        """Extracts a connected "disease module" from the network.

        This method defines a relevant subgraph, or "disease module," centered
        around a specific set of seed genes. It first determines which seeds to
        use based on the `seed_cluster_id`. It can use a specific seed cluster,
        default to the largest one, or use all provided seeds.

        It then performs a Random Walk with Restart (RWR) from these seeds and
        uses the resulting probabilities to identify a connected module. This is
        done by calling the `extract_connected_module` function, which combines
        the seeds with the top `k` most-visited nodes and ensures the final
        subgraph is connected.

        The resulting module and its corresponding subgraph are stored in the
        `self.disease_module` and `self.connected_subgraph` attributes.

        Args:
            seed_cluster_id (int, optional):
                The ID of a specific seed cluster (from `explore_seed_clusters`)
                to use for module extraction. If None, it defaults to the largest
                available seed cluster. If no clusters are defined, it uses all
                initial seeds. Defaults to None.
            scaling (bool, optional):
                Whether to apply degree-based scaling during the RWR calculation.
                Defaults to True.
            k (int, optional):
                The number of top-ranked genes (excluding seeds) to include in
                the initial module definition. Defaults to 200.

        Returns:
            self:
                The Endotyper object, with `disease_module` and
                `connected_subgraph` attributes updated.
        """
        if seed_cluster_id is None and self.seed_clusters is not None:
            print(f"No seed cluster ID provided, defaulting to largest seed cluster")
            seeds = max(self.seed_clusters.values(), key=len)

        elif seed_cluster_id is not None and len(self.seed_clusters[f'cluster_seed_{seed_cluster_id}']) > 0:
            print(f"Using seed cluster ID {seed_cluster_id} with {len(self.seed_clusters[f'cluster_seed_{seed_cluster_id}'])} seeds")
            seeds = self.seed_clusters[f'cluster_seed_{seed_cluster_id}']

        else:
            print(f"No seed cluster ID provided, using all seeds")
            seeds = self.seeds
    
        rwr_results = rwr(self.network, seeds, scaling,
                                       self.rwr_matrix, self.scaling_matrix,
                                       self.idx_ensembl)
        
        self.disease_module, self.connected_subgraph = extract_connected_module(self.network, seeds,
                                                            rwr_results, k=k)

        print(f"Connected module extracted with {self.connected_subgraph.number_of_nodes()} nodes and {self.connected_subgraph.number_of_edges()} edges")
        return self

    def disease_module_null_model(self, seeds=None, k=200, scaling=True, n_sims=1000,
                                  n_bins=50, match_internal_edges=False, random_state=42):
        """Tests whether the seeds need fewer genes than random genes to form a connected module.

        Runs the procedure of `extract_disease_module` (top `k` RWR genes, then more until the
        module is connected) for the seeds and for `n_sims` random gene sets in which every
        seed is replaced by a random gene from the same degree bin.

        Args:
            seeds (list, optional): Seed genes to test, e.g. one entry of `self.seed_clusters`.
                Defaults to all seeds.
            k (int, optional): Number of top-ranked genes always added. Use the same value as in
                `extract_disease_module`. Defaults to 200.
            scaling (bool, optional): Degree scaling of the RWR, as in `extract_disease_module`.
                Defaults to True.
            n_sims (int, optional): Number of random gene sets. Defaults to 1000.
            n_bins (int, optional): Number of quantile degree bins. Defaults to 50.
            match_internal_edges (bool, optional): Keep only random sets with as many edges
                between their genes as the seeds. Defaults to False.
            random_state (int, optional): Seed of the random number generator. Defaults to 42.

        Returns:
            tuple[dict, pd.DataFrame]: Summary (observed numbers of added genes, null mean and
                sd, z-scores, one-sided empirical p-values) and the values of every random set.
                See `null_model.disease_module_null_model`.
        """
        if self.rwr_matrix is None:
            raise ValueError("Run prepare_rwr() first")
        return disease_module_null_model(self.network, self.seeds if seeds is None else seeds,
                                         self.rwr_matrix, k=k, scaling=scaling, n_sims=n_sims,
                                         n_bins=n_bins, match_internal_edges=match_internal_edges,
                                         random_state=random_state)


    def define_local_neighborhood(self, neighbor_percentage=1, scaling=True):

        """
        Defines the local neighborhood for each gene in the disease module using Random Walk with Restart (RWR).
        and extract the top n% genes from the visiting probabilities around each gene.

        Args:
            neighbor_percentage (int): Percentage of top genes to identify.
            scaling (bool): Whether to apply scaling to the RWR.

        """
  

        self.expanded_neighborhoods = calculate_top_genes(self.network,
                                                            self.disease_module,
                                                            self.rwr_matrix,
                                                            self.scaling_matrix,
                                                            self.idx_ensembl,
                                                            neighbor_percentage,
                                                            scaling=scaling)
        return self
    

    def annotate_local_neighborhood(self, list_enrichr_lib:[str], organism='Human', sig_threshold=0.01, force_download=False):

        """ Get the Gene Ontology (GO) terms for a given gene and its RWR defined neighbors.
        This function uses the Enrichr library to perform Gene Set Enrichment Analysis (GSEA)
        and returns significant terms for the expanded neighborhood of genes (significance threshold = p-value for enrichment).

        Args:
            list_enrichr_lib ([str]): A list of Enrichr library names to use for GSEA.
            organism (str): The organism for which the GSEA is performed. Default is 'Human'.
            sig_threshold (float): The significance threshold for the GSEA results. Default is 0.01.

        """
        term_library_all = dd(list)
        if force_download:
            print("Forcing re-download of Enrichr library...")
            for enrichr_lib in list_enrichr_lib:
                term_library = download_enrichr_library(enrichr_lib, organism=organism, force_download=force_download)
                print(f"Downloaded {enrichr_lib} library with {len(term_library)} terms.")
                for term, genes in term_library.items():
                    term_library_all[term].extend(genes)
        
        else:
            for enrichr_lib in list_enrichr_lib:
                print(f"Using {enrichr_lib} library...")
                term_library = download_enrichr_library(enrichr_lib, organism=organism)
                for term, genes in term_library.items():
                    term_library_all[term].extend(genes)

        top_genes = self.expanded_neighborhoods
        print(f"Annotating local neighborhoods using {list_enrichr_lib} library...")
        self.neighborhood_annotation = get_module_neighborhood_terms_dict(top_genes,
                                                                          term_library_all,
                                                                          sig_threshold = sig_threshold)
        return self

    
    def define_kl_endotypes(self,distance_metric: str = 'hamming', linkage_method: str = 'complete',alpha: float = 0.01, sibling_alpha: float = 0.001):

        """
        Define endotypes based on KL divergence.
        This function computes the feature matrix from the neighborhood annotations (binary matrix) that describes which
        enrichment terms are present for each gene based on the enrichment of the gene +local neighborhood.
        The feature matrix is a binary matrix where rows are genes and columns are enrichment terms.
        Each entry is 1 if the term is present for the gene, and 0 otherwise.

        It then performs kl divergence clustering to identify endotypes.
        Args:
            alpha (float): Significance level of the child-parent (edge) test. Defaults to 0.01.
            sibling_alpha (float): Significance level of the sibling test. Defaults to 0.001.
        Returns:
            self: The Endotyper object with the endotypes defined.
        """
        # make feature matrix
        self.feature_matrix = compute_feature_matrix(self.neighborhood_annotation)
        # recursive clustering
        self.endotypes = kl_clustering_endotypes(data = self.feature_matrix,
                                                  distance_metric=distance_metric,
                                                  linkage_method=linkage_method,
                                                  alpha=alpha,
                                                  sibling_alpha=sibling_alpha)

        return self
    


    def plot_endotypes(self, node_size: list = ['degree', 'betweenness'], layout: str = 'spring', path_length: int = 2):

        """Plots multiple endotypes on the network.
            This function visualizes the identified endotypes on the connected subnetwork (disease module),
            highlighting the nodes that belong to each endotype.
            
            Args:
                node_size (list, optional): network measures to use for node sizing.
                Defaults to ['degree', 'betweenness'].
                layout (str, optional): The layout algorithm to use for the network plot. Defaults to 'spring'.
                path_length (int, optional): The path length to use for shortest path calculations. Defaults to 2.
            """
        
        plot_multiple_endotypes(self.endotypes[2], 
                                      self.network, self.seeds, 
                                      size_height=10, size_width=10, 
                                      node_size= node_size, 
                                      path_length=path_length,
                                      limit_lcc=True,
                                      layout=layout
                                      )
    

    def plot_endotype_grid(self, size_height=500, size_width=500, ncols=2, node_size='degree', 
                           path_length=2, layout_seed=2025, 
                           enrichr_lib=None, top_terms=5, 
                           gsea_plot_type='dotplot', enrichment_cutoff=0.05):
        """Plots endotypes in a grid layout using Plotly with optional GSEA visualization.
        
        This function creates an interactive grid visualization of all identified endotypes,
        showing each endotype as a separate subnetwork and the associated enrichment of the nodes
        present in the endotype specific subnetwork.

        
        Args:
            size_height (int, optional): Height of each subplot in pixels. Defaults to 500.
            size_width (int, optional): Width of each subplot in pixels. Defaults to 500.
            ncols (int, optional): Number of columns in the grid layout. Defaults to 3.
            node_size (str or int, optional): Determines the centrality measure for node sizing.
                Options are 'betweenness' or 'degree'. If integer, used as fixed node size. Defaults to 'degree'.
            path_length (int, optional): Length of shortest paths to consider between endotype genes. Defaults to 2.
            layout_seed (int, optional): Seed for the spring layout. Defaults to 2025.
            enrichr_lib (str or list of str, optional): Name(s) of Enrichr libraries for enrichment.
                If None, no enrichment is performed. Defaults to None.
            top_terms (int, optional): Number of top enriched terms to display. Defaults to 5.
            gsea_plot_type (str, optional): Enrichment plot type. Only 'dotplot' is supported. Defaults to 'dotplot'.
            enrichment_cutoff (float, optional): P-value cutoff for enrichment terms. Defaults to 0.05.
            
        Returns:
            Plotly figure and optionally GSEA enrichment results if enrichr_lib is provided.
        """
        # Combine endotypes from different iterations into a single dictionary
        endotype_clustering_joined = {}
        
        # Check if endotypes is from KL clustering (tuple) or recursive clustering (dict)
        if isinstance(self.endotypes, tuple):
            # KL clustering returns (predicted_labels, cluster_assignments, cluster_dict)
            # cluster_dict is at index 2
            endotype_clustering_joined = self.endotypes[2]
        else:
            # Old recursive clustering returns nested dict with iterations
            for iteration_key in self.endotypes.keys():
                for endotype in self.endotypes[iteration_key].keys():
                    endotype_clustering_joined[f"{iteration_key}_{endotype}"] = self.endotypes[iteration_key][endotype]
        
        return plot_endotype_grid(endotype_clustering_joined, 
                                  self.network, 
                                  self.seeds, 
                                  size_height=size_height, 
                                  size_width=size_width, 
                                  ncols=ncols, 
                                  node_size=node_size, 
                                  path_length=path_length, 
                                  layout_seed=layout_seed, 
                                  layout='spring', 
                                  limit_lcc=True, 
                                  enrichr_lib=enrichr_lib, 
                                  organism='Human', 
                                  top_terms=top_terms, 
                                  force_download=False, 
                                  gsea_plot_type=gsea_plot_type,
                                  enrichment_cutoff=enrichment_cutoff)
    
    def plot_endotypes_metagraph(self, filter_size_endotypes=True, node_size=15):
        """ 
        Build an endotype metagraph visualization where individual endotype subgraphs 
        (positioned via spring layout) are clustered at meta-positions (determined by 
        inter-endotype connectivity), then globally scaled and rendered with colored 
        hulls, intra-endotype edges, inter-endotype connections, and seed gene 
        highlighted using datamapplot and matplotlib.
        
        Args:
            filter_size_endotypes (bool, optional): Choose to filter endotypes by size:
                select only endotypes subgraphs with at least one edge and more than 5 nodes.
                Defaults to True.
            node_size (int, optional): Size of nodes in the plot. Defaults to 15.
        """
        
        # Check if endotypes is from KL clustering (tuple) or recursive clustering (dict)
        if isinstance(self.endotypes, tuple):
            # KL clustering returns (predicted_labels, cluster_assignments, cluster_dict)
            # cluster_dict is at index 2
            endotype_clustering_joined = self.endotypes[2]
        else:
            # Old recursive clustering returns nested dict with iterations
            for iteration_key in self.endotypes.keys():
                for endotype in self.endotypes[iteration_key].keys():
                    endotype_clustering_joined[f"{iteration_key}_{endotype}"] = self.endotypes[iteration_key][endotype]
        
        plot_endotypes_metagraph(self.network, endotype_clustering_joined, self.seeds, filter_size_endotypes, node_size)

    def plot_endotypes_metagraph(self, filter_size_endotypes=True, node_size=15):
        """ 
        Build an endotype metagraph visualization where individual endotype subgraphs 
        (positioned via spring layout) are clustered at meta-positions (determined by 
        inter-endotype connectivity), then globally scaled and rendered with colored 
        hulls, intra-endotype edges, inter-endotype connections, and seed gene 
        highlighted using datamapplot and matplotlib.
        
        Args:
            filter_size_endotypes (bool, optional): Choose to filter endotypes by size:
                select only endotypes subgraphs with at least one edge and more than 5 nodes.
                Defaults to True.
            node_size (int, optional): Size of nodes in the plot. Defaults to 15.
        """
        # Combine endotypes from different iterations into a single dictionary
        endotype_clustering_joined = {}
        
        # Check if endotypes is from KL clustering (tuple) or recursive clustering (dict)
        if isinstance(self.endotypes, tuple):
            # KL clustering returns (predicted_labels, cluster_assignments, cluster_dict)
            # cluster_dict is at index 2
            endotype_clustering_joined = self.endotypes[2]
        else:
            # Old recursive clustering returns nested dict with iterations
            for iteration_key in self.endotypes.keys():
                for endotype in self.endotypes[iteration_key].keys():
                    endotype_clustering_joined[f"{iteration_key}_{endotype}"] = self.endotypes[iteration_key][endotype]
        
        plot_endotypes_metagraph(self.network, endotype_clustering_joined, self.seeds, filter_size_endotypes, node_size)












