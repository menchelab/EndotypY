import matplotlib.pyplot as plt #type: ignore
import seaborn as sns #type: ignore
import networkx as nx  
import numpy as np 
import copy
import datamapplot
import math
from scipy.spatial.distance import pdist
from scipy.spatial import ConvexHull
from itertools import combinations
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gseapy as gp #type: ignore
from .utils import download_enrichr_library




# =============================================================================
# PLOT THE WHOLE ENDOTYPE SUBGRAPH
# =============================================================================

def plot_endotype(endotype, G, seed_genes,size_height=14, size_width=14,node_size='betweenness',path_length=2,endotype_color='cornflowerblue',layout_seed=2025,return_plot=True):
    """
    Draws a subgraph of the PPI network containing the endotype genes and their shortest paths.

    Parameters:
    -------
    endotype: list
        List of endotype genes to be highlighted in the graph.
    G: networkx.Graph
        The Graph object representing the reference network
    seed_genes: list
        List of seed genes used for endotype identification.
    size_height: int, optional
        Height of the figure in inches.
    size_width: int, optional
        Width of the figure in inches.
    node_size: str, optional
        Determines the centrality measure for size of the nodes in the graph. Options are 'betweenness' or 'degree'.
    path_length: int, optional
        The length of the shortest paths to consider between endotype genes. Default is 2.
    endotype_color: str, optional
        Color used to highlight the endotype genes in the graph. Default is 'orange'.
    layout_seed: int, optional
        Seed for the spring layout of the graph.
    return_plot: bool, optional
        If True, the function will not plot the graph but will still return the subgraph.
    
    Returns:
    -------
    subgraph: networkx.Graph
        The subgraph containing the endotype genes and their shortest paths.    
    """
    G_copy = G.copy()  # Create a copy of the graph to avoid modifying the original
    # Compute the edges in the shortest paths between sauna genes
    sauna = endotype
    shortest_path_edges = set()
    for i in range(len(sauna)):
        for j in range(i + 1, len(sauna)):
            if sauna[i] in G_copy and sauna[j] in G_copy:
                if nx.has_path(G_copy, source=sauna[i], target=sauna[j]):
                    path = nx.shortest_path(G_copy, source=sauna[i], target=sauna[j])
                    if len(path) - 1 <= path_length:  # Check if the path length is within the limit
                        # Add edges from the path to the set
                        shortest_path_edges.update(zip(path[:-1], path[1:]))

    # Create subgraph with only the edges in the shortest paths
    subgraph = nx.Graph()
    subgraph.add_edges_from(shortest_path_edges)
    # Remove duplicate edges

    # Limit to the largest connected component
    #largest_cc = max(nx.connected_components(subgraph), key=len)
    #subgraph = subgraph.subgraph(largest_cc)

    # Draw the subgraph with improved aesthetics
    node_colors = ['gray' if node not in sauna else endotype_color for node in subgraph.nodes()]
    node_border_colors = ['black' if node in seed_genes else 'None' for node in subgraph.nodes()]
    node_font_sizes = [12 if node in seed_genes else 10 for node in subgraph.nodes()]

    # Draw nodes based on betweenness centrality
    if node_size == 'betweenness':
        # Calculate betweenness centrality for node sizes
        betweenness_centrality = nx.betweenness_centrality(subgraph)
        node_sizes = [600 * betweenness_centrality[node] for node in subgraph.nodes()]
    
    if node_size == 'degree':
        # Calculate degree for node sizes
        degree_centrality = dict(subgraph.degree())
        node_sizes = [600* degree_centrality[node] for node in subgraph.nodes()]

    if return_plot:
        plt.figure(figsize=(size_width, size_height))
        pos = nx.spring_layout(subgraph,seed=layout_seed)
        # Draw nodes with border colors
        nx.draw_networkx_nodes(subgraph, pos, node_size=node_sizes, node_color=node_colors, edgecolors=node_border_colors, linewidths=1.5)

        # Draw edges
        nx.draw_networkx_edges(subgraph, pos, alpha=0.5, edge_color='gray', width=1)

        # Add labels with custom font sizes
        for node, (x, y) in pos.items():
            plt.text(x, y, node, fontsize=node_font_sizes[list(subgraph.nodes()).index(node)], ha='center', va='center', color='black')

        # Add title and remove axis
        plt.title('Network of Endotype Genes', fontsize=16, fontweight='bold')
        plt.axis('off')
    
        # Add legend 
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', label='Endotype Genes', markerfacecolor=endotype_color, markersize=10),
            plt.Line2D([0], [0], marker='o', color='w', label='Seed Genes', markerfacecolor='gray', markersize=10, markeredgecolor='black')
        ]
        plt.legend(handles=legend_elements, loc='upper right', fontsize=12)
        plt.show()

    # Add node color as node attribute
    for node in subgraph.nodes():
        subgraph.nodes[node]['color'] = 'gray' if node not in sauna else endotype_color
        subgraph.nodes[node]['origin'] = f'endotype_{endotype[0]}' if node in sauna else 'Linker gene'

    return subgraph

# =============================================================================
# PLOT MULTIPLE ENDOTYPES IN A SINGLE PLOT
# =============================================================================

def plot_multiple_endotypes(endotypes, G, seed_genes, size_height=14, size_width=14, node_size=100, path_length=2, layout_seed=2025, layout='spring', limit_lcc=True):
    """
    Draws multiple endotypes in a single plot.

    Parameters:
    -------
    endotypes: dict of lists
        Dictionary where keys are endotype names and values are lists of endotype genes.
    G: networkx.Graph
        The Graph object representing the reference network.
    seed_genes: list
        List of seed genes used for endotype identification.
    size_height: int, optional
        Height of the figure in inches.
    size_width: int, optional
        Width of the figure in inches.
    node_size: str or int, optional
        Determines the centrality measure for size of the nodes in the graph. Options are 'betweenness' or 'degree'. If integer, it is used as a fixed node size.
    path_length: int, optional
        The length of the shortest paths to consider between endotype genes. Default is 2.
    layout_seed: int, optional
        Seed for the spring layout of the graph.

    Returns:
    -------
    combined_subgraph: networkx.Graph
        Combined graph containing all endotypes and their shortest paths.
    """

    # Create a local copy of the graph to avoid modifying external variables
    local_G = copy.deepcopy(G)

    # Generate colors for endotypes
    endotype_colors = sns.color_palette("hsv", n_colors=len(endotypes))
    #endotype_colors = [f"rgb({int(c[0]*255)}, {int(c[1]*255)}, {int(c[2]*255)})" for c in endotype_colors]

    # Combine all endotypes into a single graph
    combined_subgraph = nx.Graph()
    all_subgraphs = []
    for i, (endotype_name, endotype_genes) in enumerate(endotypes.items()):
        subgraph = plot_endotype(endotype_genes, local_G, seed_genes,
                                    path_length=path_length,
                                    endotype_color=endotype_colors[i], layout_seed=layout_seed,
                                    return_plot=False)
        all_subgraphs.append(subgraph)
        # Combine the subgraph into the main graph
        combined_subgraph = nx.compose(combined_subgraph, subgraph)
        
    for grafo in all_subgraphs:
        for node in combined_subgraph.nodes():
            if node in grafo.nodes():
                # Update node attributes for endotype and color
                if grafo.nodes[node]['color'] != 'gray':
                    combined_subgraph.nodes[node]['color'] = grafo.nodes[node]['color']
                    combined_subgraph.nodes[node]['endotype'] = grafo.nodes[node]['origin']
                else:
                    continue
            else:
                continue

    # Limit to the largest connected component if specified
    if limit_lcc:
        largest_cc = max(nx.connected_components(combined_subgraph), key=len)
        combined_subgraph = combined_subgraph.subgraph(largest_cc)

    # Draw the combined subgraph with improved aesthetics
    node_colors = [combined_subgraph.nodes[node].get('color') for node in combined_subgraph.nodes()]
    node_border_colors = ['black' if node in seed_genes else 'gray' for node in combined_subgraph.nodes()]
    node_font_sizes = [8 if node in seed_genes else 5 for node in combined_subgraph.nodes()]
    if node_size == 'betweenness':
        # Calculate betweenness centrality for node sizes
        betweenness_centrality = nx.betweenness_centrality(combined_subgraph)
        node_sizes = [600 * betweenness_centrality[node] for node in combined_subgraph.nodes()]
    if node_size == 'degree':
        # Calculate degree for node sizes
        degree_centrality = dict(combined_subgraph.degree())
        node_sizes = [10 * degree_centrality[node] for node in combined_subgraph.nodes()]
    # if node_size is integer, use it as a fixed node size
    if node_size is False:
        node_sizes = [600] * len(combined_subgraph.nodes())
    elif isinstance(node_size, int):
        # Use the provided integer as a fixed node size
        node_sizes = [node_size] * len(combined_subgraph.nodes())
    elif node_size is None:
        # Use a default fixed node size if node_size is None
        node_sizes = [600] * len(combined_subgraph.nodes())
    
    plt.figure(figsize=(size_width, size_height))
    if layout == 'spring':
        pos = nx.spring_layout(combined_subgraph, seed=layout_seed)
    elif layout == 'kk':
        pos = nx.kamada_kawai_layout(combined_subgraph)

    # Draw nodes with border colors
    nx.draw_networkx_nodes(combined_subgraph, pos, node_size=node_sizes, node_color=node_colors, edgecolors=node_border_colors, linewidths=1.5)
    # Draw edges
    nx.draw_networkx_edges(combined_subgraph, pos, alpha=0.5, edge_color='gray', width=1)
    # Add labels with custom font sizes
    for node, (x, y) in pos.items():
        plt.text(x, y, node, fontsize=node_font_sizes[list(combined_subgraph.nodes()).index(node)], ha='center', va='center', color='black')
    # Add title and remove axis
    plt.title('Network of Multiple Endotypes', fontsize=16, fontweight='bold')
    plt.axis('off')
    # Add legend indicating the color of each endotype
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', label=f'Endotype: {name}', markerfacecolor=color, markersize=8) for name, color in zip(endotypes.keys(), endotype_colors)]
    legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', label='Seed Genes', markersize=8, markeredgecolor='black'))
    plt.legend(handles=legend_elements, loc='upper right', fontsize=6)
    plt.show()

    return combined_subgraph

# =============================================================================
# PLOT MULTIPLE ENDOTYPES IN A GRID, OPTIONALLY WITH GSEA
# =============================================================================

def plot_endotype_grid(endotypes, G, seed_genes, size_height=500, size_width=500, ncols=3, node_size='degree', 
                       path_length=2, layout_seed=2025, layout='spring', limit_lcc=True, 
                       enrichr_lib=None, organism='Human', top_terms=5, force_download=False, 
                       gsea_plot_type='dotplot'):
    """
    Draws multiple endotypes in a grid of subplots using Plotly, with optional GSEA visualization.

    Parameters:
    -------
    endotypes: dict of lists
        Dictionary where keys are endotype names and values are lists of endotype genes.
    G: networkx.Graph
        The Graph object representing the reference network.
    seed_genes: list
        List of seed genes used for endotype identification.
    size_height: int, optional
        Height of each subplot in pixels.
    size_width: int, optional
        Width of each subplot in pixels.
    ncols: int, optional
        Number of columns in the grid layout.
    node_size: str or int, optional
        Determines the centrality measure for size of the nodes in the graph. Options are 'betweenness' or 'degree'. If integer, it is used as a fixed node size.
    path_length: int, optional
        The length of the shortest paths to consider between endotype genes. Default is 2.
    layout: str, optional
        The layout algorithm to use for positioning nodes. Options are 'spring' or 'kk'
    layout_seed: int, optional
        Seed for the spring layout of the graph.
    limit_lcc: bool, optional
        If True, limits each endotype subgraph to its largest connected component.
    enrichr_lib: str, optional
        Name of the Enrichr library to use for GSEA. If None, no GSEA is performed.
    organism: str, optional
        Organism for GSEA. Default is 'Human'.
    top_terms: int, optional
        Number of top enriched terms to display in plots. Default is 5.
    force_download: bool, optional
        Force re-download of Enrichr library. Default is False.
    gsea_plot_type: str, optional
        Type of plot for GSEA results. Options: dotplot and pie. Default is 'dotplot'.

    Returns:
    -------
    fig: plotly.graph_objects.Figure
        The Plotly figure containing the grid of endotype plots.
    enrichment_results: dict, optional
        Dictionary of GSEA results for each endotype (only if enrichr_lib is provided).
    """

    num_endotypes = len(endotypes)
    
    # Determine subplot structure based on whether GSEA is enabled
    if enrichr_lib is not None:
        # Load enrichr library
        term_library = download_enrichr_library(enrichr_lib, organism=organism, force_download=force_download)
        
        # Each endotype gets 2 columns (network + GSEA plot)
        total_cols = ncols * 2
        rows = (num_endotypes + ncols - 1) // ncols
        
        # Create subplot specs with different types based on plot type
        specs = []
        if gsea_plot_type == 'pie':
            plot_spec = {'type': 'domain'}
        else:
            plot_spec = {'type': 'scatter'} if gsea_plot_type in ['dotplot', 'lollipop'] else {'type': 'bar'}
        
        for _ in range(rows):
            row_specs = []
            for _ in range(ncols):
                row_specs.extend([{'type': 'scatter'}, plot_spec])
            specs.append(row_specs)
        
        # Create subplot titles
        subplot_titles = []
        for name in endotypes.keys():
            subplot_titles.extend([f'Endotype: {name}', f'GSEA: {enrichr_lib}'])
        
        fig = make_subplots(rows=rows, cols=total_cols, 
                            specs=specs,
                            subplot_titles=subplot_titles,
                            horizontal_spacing=0.05, vertical_spacing=0.1,
                            column_widths=[0.6, 0.4] * ncols)
        
        enrichment_results = {}
    else:
        # Original layout without GSEA
        cols = ncols
        rows = (num_endotypes + cols - 1) // cols
        fig = make_subplots(rows=rows, cols=cols, 
                            subplot_titles=[f'Endotype: {name}' for name in endotypes.keys()],
                            horizontal_spacing=0.05, vertical_spacing=0.1)
        enrichment_results = None

    endotype_colors = sns.color_palette("hsv", n_colors=num_endotypes)
    
    for idx, (endotype_name, endotype_genes) in enumerate(endotypes.items()):
        # Calculate row and column for network plot
        if enrichr_lib is not None:
            row = idx // ncols + 1
            network_col = (idx % ncols) * 2 + 1
            barplot_col = network_col + 1
        else:
            row = idx // ncols + 1
            network_col = idx % ncols + 1
        
        # Get subgraph for this endotype
        subgraph = plot_endotype(endotype_genes, G, seed_genes,
                                  path_length=path_length,
                                  endotype_color=endotype_colors[idx],
                                  layout_seed=layout_seed,
                                  return_plot=False)
        
        # Calculate layout
        if layout == 'spring':
            pos = nx.spring_layout(subgraph, seed=layout_seed)
        elif layout == 'kk':
            pos = nx.kamada_kawai_layout(subgraph)
        
        # Calculate node sizes
        if node_size == 'betweenness':
            betweenness = nx.betweenness_centrality(subgraph)
            node_sizes = [30 * betweenness[node] for node in subgraph.nodes()]
        elif node_size == 'degree':
            degree = dict(subgraph.degree())
            node_sizes = [5 * degree[node] for node in subgraph.nodes()]
        elif isinstance(node_size, int):
            node_sizes = [node_size] * len(subgraph.nodes())
        else:
            node_sizes = [10] * len(subgraph.nodes())
        
        # Edge trace
        edge_x, edge_y = [], []
        for edge in subgraph.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(x=edge_x, y=edge_y, mode='lines',
                                line=dict(width=0.5, color='gray'),
                                hoverinfo='none', showlegend=False)
        
        # Node trace
        node_x = [pos[node][0] for node in subgraph.nodes()]
        node_y = [pos[node][1] for node in subgraph.nodes()]
        
        # Determine node colors: endotype genes get the endotype color, linker genes are gray
        node_colors_list = []
        for node in subgraph.nodes():
            if node in endotype_genes:
                # Endotype genes get their specific color (converted to RGB string)
                rgb = endotype_colors[idx]
                node_colors_list.append(f'rgb({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)})')
            else:
                # Linker genes are gray
                node_colors_list.append('gray')
        
        # Node border: black for seed genes, none (transparent) for others
        node_border_colors = ['black' if node in seed_genes else 'rgba(0,0,0,0)' for node in subgraph.nodes()]
        node_border_widths = [2 if node in seed_genes else 0 for node in subgraph.nodes()]
        
        node_text = list(subgraph.nodes())
        
        # Scale text size based on node size
        if node_size == 'betweenness' or node_size == 'degree':
            # Scale text size proportionally to node size
            text_sizes = [max(6, min(12, size/3)) for size in node_sizes]
        else:
            text_sizes = [8] * len(subgraph.nodes())
        
        node_trace = go.Scatter(x=node_x, y=node_y, mode='markers+text',
                                marker=dict(size=node_sizes, color=node_colors_list,
                                           line=dict(width=node_border_widths, color=node_border_colors)),
                                text=node_text, textposition='middle center',
                                textfont=dict(size=text_sizes), hoverinfo='text',
                                showlegend=False)
        
        fig.add_trace(edge_trace, row=row, col=network_col)
        fig.add_trace(node_trace, row=row, col=network_col)
        
        # Update axes for network plot
        fig.update_xaxes(showgrid=False, zeroline=False, visible=False, row=row, col=network_col)
        fig.update_yaxes(showgrid=False, zeroline=False, visible=False, row=row, col=network_col)
        
        # Run GSEA and add plot if enrichr_lib is provided
        if enrichr_lib is not None:
            # Perform enrichment analysis
            enr = gp.enrich(gene_list=endotype_genes,
                           gene_sets=term_library,
                           #organism=organism,
                           outdir=None,
                           cutoff=0.05,
                           verbose=False)
            
            enrichment_results[endotype_name] = enr.results
            
            # Get top terms
            if hasattr(enr.results, 'empty') and not enr.results.empty:
                top_results = enr.results.nsmallest(top_terms, 'Adjusted P-value')
                
                # Extract data
                terms = top_results['Term'].tolist()
                neg_log_pvals = -np.log10(top_results['Adjusted P-value'].values)
                gene_counts = top_results['Overlap'].apply(lambda x: int(x.split('/')[0])).values
                genes_in_terms = top_results['Genes'].tolist()  # Get the actual genes for each term
                
                # Truncate long term names
                terms_short = [term[:40] + '...' if len(term) > 40 else term for term in terms]
                
                # Get endotype color as RGB string
                endotype_rgb = f'rgb({int(endotype_colors[idx][0]*255)}, {int(endotype_colors[idx][1]*255)}, {int(endotype_colors[idx][2]*255)})'
                
                # Create appropriate plot based on gsea_plot_type                
                if gsea_plot_type == 'dotplot':
                    # Dot plot with gene count as marker size
                    gsea_trace = go.Scatter(
                        x=neg_log_pvals,
                        y=terms_short,
                        mode='markers',
                        marker=dict(
                            size=gene_counts * 3,  # Scale for visibility
                            color=endotype_rgb,
                            line=dict(width=1, color='darkgray')
                        ),
                        customdata=list(zip(gene_counts, genes_in_terms)),
                        showlegend=False,
                        hovertemplate='<b>%{y}</b><br>Adjusted p-value (-log10): %{x:.2f}<br>Gene count: %{customdata[0]}<br>Genes: %{customdata[1]}<extra></extra>'
                    )
                    fig.add_trace(gsea_trace, row=row, col=barplot_col)
                    fig.update_xaxes(title_text='Adjusted p-value (-log10)', row=row, col=barplot_col)
                    fig.update_yaxes(showticklabels=False, row=row, col=barplot_col)
                
                elif gsea_plot_type == 'pie':
                    # Pie chart
                    # Use normalized -log10 p-values as values
                    pie_trace = go.Pie(
                        labels=terms_short,
                        values=neg_log_pvals,
                        marker=dict(
                            colors=[endotype_rgb] * len(terms_short),
                            line=dict(color='white', width=2)
                        ),
                        textfont=dict(size=8),
                        customdata=list(zip(gene_counts, genes_in_terms)),
                        hovertemplate='<b>%{label}</b><br>Adjusted p-value (-log10): %{value:.2f}<br>Gene count: %{customdata[0]}<br>Genes: %{customdata[1]}<extra></extra>',
                        showlegend=False
                    )
                    fig.add_trace(pie_trace, row=row, col=barplot_col)

                else:
                    # Unsupported plot type
                    raise ValueError(f"Unsupported gsea_plot_type: {gsea_plot_type}. Supported types are 'dotplot' and 'pie'.")

                
            else:
                # No significant enrichment found
                fig.add_annotation(
                    text="No significant<br>enrichment",
                    xref=f"x{barplot_col}" if barplot_col > 1 else "x",
                    yref=f"y{barplot_col}" if barplot_col > 1 else "y",
                    x=0.5, y=0.5,
                    showarrow=False,
                    font=dict(size=12),
                    row=row, col=barplot_col
                )
    
    # Update overall layout
    if enrichr_lib is not None:
        fig.update_layout(height=size_height * rows, width=size_width * ncols * 2,
                          title_text="Network of Multiple Endotypes with GSEA", showlegend=False)
        fig.show()
    else:
        fig.update_layout(height=size_height * rows, width=size_width * ncols,
                          title_text="Network of Multiple Endotypes", showlegend=False)
        fig.show()
        return None

# =============================================================================
# PLOT THE ENDOTYPE SUBGRAPHS AS A METAGRAPH
# ============================================================================

def create_endotype_subgraphs_and_combined(G, d_clusters, filter_size_endotypes):
    
    """
    Create subgraphs for each endotype and a combined subgraph containing all 
    endotypes OR only endotypes with at least one edge and more than 5 nodes.

    Parameters:
    -----------
    G : nx.Graph
        The original full network graph
    d_clusters : dict
        A dictionary where keys are endotype identifiers and values are 
        lists of genes belonging to each endotype
    filter_size_endotypes : bool
        If True, only include endotype subgraphs with at least one edge and 
        more than 5 nodes.

    Returns:
    --------
    dict
        A dictionary where keys are endotype identifiers and values are 
        the corresponding subgraphs
    nx.Graph 
        A combined subgraph containing all endotype genes
    """
    genes_endo = []
    d_endotypes_graphs = {}
    for k,cl in d_clusters.items():
        genes = []
        for g in cl:
            genes.append(str(g))
            genes_endo.append(str(g))
            
        subG = G.subgraph(genes).copy()
        if filter_size_endotypes:
            if subG.number_of_edges() > 0 and subG.number_of_nodes() > 5:
                d_endotypes_graphs[k] = subG
        else:
            d_endotypes_graphs[k] = subG
            
    genes_endotypes = set(genes_endo)
    subG_endotypes = G.subgraph(genes_endotypes).copy()
    
    return d_endotypes_graphs, subG_endotypes


def compute_number_interedges(G, d_subnetworks):
    """
    Compute the number of edges between each pair of subnetworks present
    in d_subnetworks.
    
    Parameters:
    -----------
    G : nx.Graph
        The original full network graph
    d_subnetworks : dict
        A dictionary where keys are subnetwork identifiers and values are 
        the corresponding subgraphs
    
    Returns:
    --------
    dict
        A dictionary mapping key tuples from d_subnetworks to the number 
        of edges between the corresponding subnetworks.
    """

    d_num_interedges = {}
    endotypes = list(d_subnetworks.items())
    pair_endotypes = combinations(endotypes, 2)

    for (k1, g1), (k2, g2) in pair_endotypes:
        nodes_g1 = set(g1.nodes())
        nodes_g2 = set(g2.nodes())
        n_edges_g1 = g1.number_of_edges()
        n_edges_g2 = g2.number_of_edges()

        union_nodes = nodes_g1 | nodes_g2
        n_edges_union = G.subgraph(list(union_nodes)).number_of_edges()
        
        n_between = n_edges_union - n_edges_g1 - n_edges_g2

        d_num_interedges[(k1, k2)] = int(n_between)

    return d_num_interedges


def create_meta_positions_endotypes(d_num_interedges_endotypes, k=60): 
    """
    Create a meta-graph of endotypes based on inter-edge counts and 
    compute positions for each endotype meta-node using spring layout.
    
    Parameters:
    -----------
    d_num_interedges_endotypes : dict
        A dictionary mapping key tuples from endotypes to the number 
        of edges between the corresponding endotypes.
    k : float
        Optimal distance between nodes in the spring layout.
    
    Returns:
    --------
    dict
        A dictionary mapping endotype identifiers to their computed
        meta-node positions as (x, y) coordinates.
    """

    # create a meta-graph of endotypes based on inter-edge counts
    interedge_list = []
    for (k1, k2), n_edges in d_num_interedges_endotypes.items():
        if n_edges > 0:
            interedge_list.append((k1, k2, n_edges))

    G_meta_endotypes = nx.Graph()
    G_meta_endotypes.add_weighted_edges_from(interedge_list)

    # use spring layout to position meta-nodes
    pos = nx.spring_layout(G_meta_endotypes, seed=42, iterations=300, k=k)

    # store the coordinates in a dictionary
    nodes_order = list(G_meta_endotypes.nodes())
    meta_pos = np.vstack([pos[n] for n in nodes_order])
    d_endotype_meta_pos = {n: meta_pos[i] for i, n in enumerate(nodes_order)}

    return d_endotype_meta_pos


def scale_and_position_endotype_subgraphs(d_endotypes_graphs,
                                          d_endotype_meta_pos, 
                                          meta_distance_scaling=0.12): 
    """
    Scale each individual endotype subgraph to fit within its meta-node 
    spacing.

    Parameters:
    -----------
    d_endotypes_graphs : dict
        A dictionary where keys are endotype identifiers and values are 
        the corresponding subgraphs
    d_endotype_meta_pos : dict
        A dictionary mapping endotype identifiers to their computed
        meta-node positions as (x, y) coordinates.  
    meta_distance_scaling : float
        Multiplier for cluster diameter relative to meta-node spacing and 
        min meta distance.    
        
    Returns:
    --------
    dict
        A dictionary mapping gene names to their final (x, y) positions 
        after scaling and positioning.
    """   
    # collect meta-centers and compute min inter-meta distance
    meta_coords = np.array(list(d_endotype_meta_pos.values()))

    if len(meta_coords) > 1:
        # pairwise distances
        dists = []
        for (i, a), (j, b) in combinations(enumerate(meta_coords), 2):
            dists.append(np.linalg.norm(a - b))
        min_meta_dist = max(1e-6, np.min(dists))
    else:
        min_meta_dist = 1.0
        
    # print("all pairwise meta-node distances:", dists)

    # maximum allowed diameter for any subgraph cluster (so clusters don't overlap)
    max_cluster_diam = min_meta_dist * meta_distance_scaling


    # build final positions for every gene by centering+scaling each subgraph at its meta-position
    final_pos_unscaled = {}

    # precompute node counts for scale factor (give bigger clusters more space)
    node_counts = {k: g.number_of_nodes() for k, g in d_endotypes_graphs.items()}

    for k, endograph in d_endotypes_graphs.items():
        nodes = list(endograph.nodes())
        
        # create local layout for each subgraph
        local_pos = nx.spring_layout(endograph, seed=42, iterations=100, k=0.8)
        # local_pos = nx.kamada_kawai_layout(endograph)
        
        P = np.vstack([local_pos[n] for n in nodes])
        # center local layout (but almost unnecessary)
        P_centered = P - P.mean(axis=0)

        # diameter of the layout coordinates
        current_diam = float(pdist(P_centered).max()) if len(P_centered) > 1 else 0.0
        current_diam = max(1e-6, current_diam)

        # set target diameter: scale with node count (sqrt) so bigger endotypes get more space
        size_factor = math.sqrt(max(1, node_counts.get(k, 1)))
        target_diam = max_cluster_diam * size_factor
        
        scale = target_diam / current_diam
        P_scaled = P_centered * scale 
        # translate cluster to its meta-node center (meta coords are in [-1,1])
        center = np.array(d_endotype_meta_pos.get(k, np.zeros(2)), dtype=float)
        P_translated = P_scaled + center

        for i, nname in enumerate(nodes):
            final_pos_unscaled[nname] = (float(P_translated[i, 0]), 
                                         float(P_translated[i, 1]))   

    return final_pos_unscaled


def scale_to_fit(final_pos_unscaled, d_endotype_meta_pos, target_extent = 8.0):
    """ 
    Ensures that the whole composition (nodes + meta-nodes) is centered and 
    scaled uniformly to fill the plotting area.
    It performs a "zoom to fit" step.
    
    Parameters:
    -----------
    final_pos_unscaled : dict
        A dictionary mapping gene names to their final (x, y) positions after 
        scaling and positioning.
    d_endotype_meta_pos : dict
        A dictionary mapping endotype identifiers to their computed meta-node 
        positions as (x, y) coordinates.
    target_extent : float
        Desired extent (width/height) of the final layout. 
        How much larger you want the spread (increase to spread endotype graphs).
        
    Returns:
    --------
    dict
        A dictionary mapping gene names to their final (x, y) positions after 
        global scaling and positioning.
        If scaling is skipped, returns the input positions unchanged.
    dict
        A dictionary mapping endotype identifiers to their final meta-node 
        positions after global scaling and positioning.
        If scaling is skipped, returns the input positions unchanged.
    
    """
    # include meta positions so they are transformed the same way as the nodes
    meta_unscaled = {k: np.array(v, dtype=float) for k, v in d_endotype_meta_pos.items()}

    genes_nodes = list(final_pos_unscaled.keys())

    # stack node coords and meta coords together for a single global bbox
    coords_nodes = np.vstack([final_pos_unscaled[g] for g in genes_nodes]) if genes_nodes else np.empty((0, 2))
    coords_meta = np.vstack(list(meta_unscaled.values())) if meta_unscaled else np.empty((0, 2))

    # combine all coords to transform them together
    if coords_meta.size:
        coords_all = np.vstack([coords_nodes, coords_meta]) if coords_nodes.size else coords_meta
    else:
        coords_all = coords_nodes

    # if nothing to scale, skip
    if coords_all.size == 0:
        return final_pos_unscaled, d_endotype_meta_pos
    else:
        xmin, xmax = coords_all[:, 0].min(), coords_all[:, 0].max()
        ymin, ymax = coords_all[:, 1].min(), coords_all[:, 1].max()
        width, height = xmax - xmin, ymax - ymin
        maxdim = max(width, height, 1e-6)

        global_scale = target_extent / maxdim
        global_center = np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0])

        # transform function
        def _transform(pts):
            return (np.array(pts, dtype=float) - global_center) * global_scale

        # apply same transform to node positions and meta positions
        final_pos = {g: tuple(_transform(final_pos_unscaled[g])) for g in final_pos_unscaled}
        d_endotype_meta_pos_scaled = {k: tuple(_transform(v)) for k, v in meta_unscaled.items()}

    return final_pos, d_endotype_meta_pos_scaled
    
    
def visualization_endotype_with_hulls(final_pos, 
                                      d_endotypes_graphs, 
                                      d_endotype_meta_pos_scaled, 
                                      d_num_interedges_endotypes, 
                                      seed_genes,
                                      node_size=15):
    """
    Visualize the endotype graphs with colored hulls and edges using the 
    datamapplot library.
    
    Parameters:
    -----------
    final_pos : dict
        A dictionary mapping gene names to their final (x, y) positions after 
        global scaling and positioning.
    d_endotypes_graphs : dict
        A dictionary where keys are endotype identifiers and values are the 
        corresponding subgraphs
    d_endotype_meta_pos_scaled : dict
        A dictionary mapping endotype identifiers to their final meta-node 
        positions after global scaling and positioning.
    d_num_interedges_endotypes : dict
        A dictionary mapping key tuples from endotypes to the number of edges
        between the corresponding endotypes.
    seed_genes : list
        List of seed genes used for endotype identification.
    node_size : int
        Size of the nodes in the plot.  
    """

    # build coords array in the expected order (genes used later)
    genes = [g for g in final_pos.keys()]
    coords = np.vstack([final_pos[g] for g in genes])

    # build list of nodes that have final positions and assign a single label per node
    gene_to_label = {}
    for k, endograph in d_endotypes_graphs.items():
        lab = str(k)
        for n in endograph.nodes():
            if n in final_pos and n not in gene_to_label:
                gene_to_label[n] = lab
    labels = np.array([gene_to_label.get(g, "unassigned") for g in genes], dtype=str)

    # create datamapplot scatter (colors assigned by label)
    fig, ax = datamapplot.create_plot(
        coords,
        labels,
        force_matplotlib=True,
        color_label_text=False,
        figsize=(14, 14),
        point_size=node_size,
        dynamic_label_size=True,
        # min_font_size=14, # does not work with version 0.2.2 but works with 0.3.0
        add_glow=False
    )

    # extract scatter and map label to color (first occurrence)
    scatter = ax.collections[0]
    colors_per_point = scatter.get_facecolors()
    unique_labels = np.unique(labels)
    label_to_color = {}
    for lab in unique_labels:
        idx = np.where(labels == lab)[0][0]
        label_to_color[lab] = colors_per_point[idx]
        
    # create coloured hull per endotype
    color_fill_alpha = 0.25

    for i, lab in enumerate(unique_labels):
        pts = coords[labels == lab]
        if pts.shape[0] < 3:
            continue
        try:
            hull = ConvexHull(pts)
            verts = pts[hull.vertices]
        except Exception:
            verts = pts

        # use the base color from label_to_color
        base_rgba = label_to_color.get(lab, None)

        centroid = verts.mean(axis=0)
        buffer_frac = 0.3  # 0.0 = no buffer, 0.1 = 10% larger
        buffered_verts = centroid + (verts - centroid) * (1.0 + buffer_frac)

        # filled coloured hull
        fill_poly = plt.Polygon(
            buffered_verts,
            closed=True,
            facecolor=(*base_rgba[:3], color_fill_alpha),
            edgecolor='none',
            zorder=1
        )
        ax.add_patch(fill_poly)

    # draw meta-edges between endotype centroids
    centroids = {}
    for k, c in d_endotype_meta_pos_scaled.items():
        centroids[str(k)] = np.array(c)

    for (u, v), w in d_num_interedges_endotypes.items():
        u_lab, v_lab = str(u), str(v)
        if u_lab in centroids and v_lab in centroids and w > 0:
            p1 = centroids[u_lab]
            p2 = centroids[v_lab]
            lw = math.sqrt(w) * 2
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 
                    color="gray", linewidth=lw, alpha=0.2, zorder=0)

    # draw intra-endotype edges on top of the scatter
    pos_coords = {g: final_pos[g] for g in genes}
    for k, endographs in d_endotypes_graphs.items():
        lab = str(k)
        color = label_to_color.get(lab, (0.7, 0.7, 0.7, 1.0))
        for u, v in endographs.edges():
            if u in pos_coords and v in pos_coords:
                p1 = pos_coords[u]
                p2 = pos_coords[v]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                        color=color, linewidth=1, alpha=0.9, zorder=2)

    # Highlight seed genes with black edge
    seed_indices = [i for i, g in enumerate(genes) if g in seed_genes]

    if seed_indices:
        seed_coords = coords[seed_indices]
        ax.scatter(
            seed_coords[:, 0],
            seed_coords[:, 1],
            s=node_size,  # Match point_size from datamapplot.create_plot
            facecolors='none', 
            edgecolors='black',
            linewidths=2, 
            zorder=2 
        )
        
    # final touches
    scatter.set_zorder(3)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.set_dpi(200)

    # create legend for endotype colors and inter-endotype edges 
    handles = []
    for lab in unique_labels:
        color = label_to_color.get(lab, (0.7, 0.7, 0.7, 0.6))
        handles.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=8, label=lab))
    
    # add legend for inter-edges
    handles.append(plt.Line2D([0], [0], color='gray', linewidth=4, alpha=0.2, label='Inter-endotype edges'))
    
    # display legend
    # ax.legend(handles=handles, loc='upper left', fontsize=14, framealpha=0.7)
    
    plt.tight_layout()
    # optionally save high-resolution png or svg image
    #fig.savefig("endotypes_highres.png", dpi=300, bbox_inches="tight")
    #fig.savefig("endotypes_highres.svg", bbox_inches="tight") 
    
    plt.show()
    
    
def plot_endotypes_metagraph(G, d_clusters, seed_genes, filter_size_endotypes=True, node_size=15):
    """
    Wrapper function to create meta positions, scale and position endotype 
    subgraphs, and visualize the final layout.
    
    Parameters:
    -----------
    G : nx.Graph
        The original full network graph
    d_clusters : dict
        A dictionary where keys are endotype identifiers and values are 
        lists of genes belonging to each endotype   
    seed_genes : list
        List of seed genes used for endotype identification.
    filter_size_endotypes : bool
        If True, only endotype subgraphs with at least one edge and more 
        than 5 nodes are considered for visualization.
    node_size : int
        Size of the nodes in the final visualization.

    """
    # create endotype subgraphs and combined graph
    d_endotypes_graphs, subG_endotypes = create_endotype_subgraphs_and_combined(G, d_clusters, filter_size_endotypes)
    
    # compute number of inter-edges between endotypes
    d_num_interedges_endotypes = compute_number_interedges(G, d_endotypes_graphs)
    
    # create meta positions for endotypes
    d_endotype_meta_pos = create_meta_positions_endotypes(d_num_interedges_endotypes, k=60)
    
    # scale and position endotype subgraphs
    final_pos_unscaled = scale_and_position_endotype_subgraphs(d_endotypes_graphs, d_endotype_meta_pos)
    
    # final global scaling to fit plotting area
    final_pos, d_endotype_meta_pos_scaled = scale_to_fit(final_pos_unscaled, d_endotype_meta_pos)
    
    # visualize the final metagraph of endotypes
    visualization_endotype_with_hulls(final_pos, 
                                      d_endotypes_graphs, 
                                      d_endotype_meta_pos_scaled, 
                                      d_num_interedges_endotypes, 
                                      seed_genes,
                                      node_size)