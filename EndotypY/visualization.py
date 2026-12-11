import io
import matplotlib.pyplot as plt #type: ignore
import seaborn as sns #type: ignore
import networkx as nx  
import numpy as np 
import copy
import os
import warnings
import plotly.graph_objects as go #type: ignore
import plotly.express as px #type: ignore
from plotly.subplots import make_subplots #type: ignore
import gseapy as gp #type: ignore
from .utils import download_enrichr_library
from IPython.display import SVG, display
from scipy.spatial.distance import pdist
from scipy.spatial import ConvexHull
from itertools import combinations
import datamapplot #type: ignore
import math
# =============================================================================
# PLOT THE WHOLE ENDOTYPE SUBGRAPH
# =============================================================================

def _as_enrichr_libraries(enrichr_lib):
    if enrichr_lib is None:
        return []
    if isinstance(enrichr_lib, str):
        return [enrichr_lib]
    return list(enrichr_lib)


def _require_pandas():
    try:
        import pandas as pd #type: ignore
    except ImportError as exc:
        raise ImportError(
            "plot_endotype_grid enrichment plots require pandas, which is normally installed with gseapy."
        ) from exc
    return pd

def _format_gene_set_database(value):
    return os.path.splitext(os.path.basename(str(value)))[0]


def _gene_set_database_order(values, preferred=None):
    pd = _require_pandas()
    observed = list(pd.Series(values).dropna().unique())
    preferred = preferred or []
    ordered = [name for name in preferred if name in observed]
    ordered.extend(sorted(name for name in observed if name not in ordered))
    return ordered


def _overlap_count(value):
    pd = _require_pandas()
    if pd.isna(value):
        return np.nan
    text = str(value)
    if "/" in text:
        return float(text.split("/", 1)[0])
    return float(text)


def _split_enrichment_genes(value):
    pd = _require_pandas()
    if pd.isna(value):
        return []
    return [gene.strip() for gene in str(value).replace(",", ";").split(";") if gene.strip()]


def _format_hover_genes(value, max_genes=20):
    genes = _split_enrichment_genes(value)
    shown = genes[:max_genes]
    suffix = f"<br>... {len(genes) - max_genes} more" if len(genes) > max_genes else ""
    return "<br>".join(shown) + suffix


def _prepare_interactive_enrichment_data(enrichment_table, endotype_name, top_terms=10, cutoff=0.05):
    pd = _require_pandas()
    if enrichment_table is None or enrichment_table.empty:
        return pd.DataFrame()

    p_col = "Adjusted P-value" if "Adjusted P-value" in enrichment_table.columns else (
        "P-value" if "P-value" in enrichment_table.columns else None
    )
    if p_col is None:
        return pd.DataFrame()

    plot_res = enrichment_table.copy()
    if (plot_res[p_col] <= cutoff).sum() == 0:
        cutoff = 1.0

    plot_res = plot_res.loc[plot_res[p_col] <= cutoff].copy()
    if plot_res.empty:
        return pd.DataFrame()

    plot_res["Endotype"] = endotype_name
    plot_res["Database"] = plot_res["Gene_set"].map(_format_gene_set_database) if "Gene_set" in plot_res.columns else "Unknown"
    plot_res["Overlap count"] = plot_res["Overlap"].map(_overlap_count) if "Overlap" in plot_res.columns else 1
    plot_res["Genes hover"] = plot_res["Genes"].map(_format_hover_genes) if "Genes" in plot_res.columns else ""
    plot_res["Gene count"] = plot_res["Genes"].map(lambda value: len(_split_enrichment_genes(value))) if "Genes" in plot_res.columns else np.nan
    plot_res["-log10(p-value)"] = -np.log10(plot_res[p_col].clip(lower=np.nextafter(0, 1)))
    plot_res["P-value used"] = plot_res[p_col]

    return (
        plot_res.sort_values(["Database", p_col])
        .groupby("Database", group_keys=False)
        .head(top_terms)
        .sort_values("-log10(p-value)", ascending=True)
    )


def _run_enrichment_for_libraries(gene_list, term_libraries, endotype_name=None):
    pd = _require_pandas()
    result_tables = []
    raw_results = {}

    for library_name, term_library in term_libraries.items():
        label = f" for endotype {endotype_name}" if endotype_name is not None else ""
        try:
            enr = gp.enrich(
                gene_list=gene_list,
                gene_sets=term_library,
                outdir=None,
                cutoff=1.0,
                verbose=False,
            )
        except Exception as exc:
            warnings.warn(
                f"No enrichment hits from {library_name}{label}; skipping this source. ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            raw_results[library_name] = pd.DataFrame()
            continue

        result_table = getattr(enr, "results", None)
        if result_table is None:
            result_table = getattr(enr, "res2d", None)

        if not isinstance(result_table, pd.DataFrame) or result_table.empty:
            warnings.warn(
                f"No enrichment hits from {library_name}{label}; skipping this source.",
                RuntimeWarning,
                stacklevel=2,
            )
            raw_results[library_name] = pd.DataFrame()
            continue

        raw_results[library_name] = result_table
        table = result_table.copy()
        table["Gene_set"] = library_name
        result_tables.append(table)

    if result_tables:
        return pd.concat(result_tables, ignore_index=True), raw_results
    return pd.DataFrame(), raw_results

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
def plot_multiple_endotypes(endotypes, G, seed_genes, size_height=18, size_width=20, node_size=100, path_length=2, layout_seed=2025, layout='spring', limit_lcc=True):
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
        #normalize betweenness centrality for better visualization
        max_betweenness = max(betweenness_centrality.values()) if betweenness_centrality else 1
        betweenness_centrality = {node: bc / max_betweenness for node, bc in betweenness_centrality.items()}
        node_sizes = [1200 * betweenness_centrality[node] for node in combined_subgraph.nodes()]
    if node_size == 'degree':
        # Calculate degree for node sizes
        degree_centrality = dict(combined_subgraph.degree())
        #normalize degree centrality for better visualization
        max_degree = max(degree_centrality.values()) if degree_centrality else 1
        degree_centrality = {node: degree / max_degree for node, degree in degree_centrality.items()}
        node_sizes = [600 * degree_centrality[node] for node in combined_subgraph.nodes()]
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
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', label=f'Endotype: {name}', markerfacecolor=color, markersize=10) for name, color in zip(endotypes.keys(), endotype_colors)]
    legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', label='Seed Genes', markersize=10, markeredgecolor='black'))
    plt.legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    # Save the plot to an in-memory SVG buffer
    svg_buffer = io.StringIO()
    plt.savefig(svg_buffer, format='svg', bbox_inches='tight')
    plt.close()  # Close the plot to prevent it from displaying in a low-resolution window
    
    # Display the SVG from the buffer.
    try:
        display(SVG(svg_buffer.getvalue()))
    except (ImportError, NameError):
        print("Could not display SVG in this environment. The plot is not shown.")

    return combined_subgraph

# =============================================================================
# PLOT MULTIPLE ENDOTYPES IN A GRID, OPTIONALLY WITH GSEA
# =============================================================================

def plot_endotype_grid(endotypes, G, seed_genes, size_height=500, size_width=500, ncols=3, node_size='degree',
                       path_length=2, layout_seed=2025, layout='spring', limit_lcc=True,
                       enrichr_lib=None, organism='Human', top_terms=5, force_download=False,
                       gsea_plot_type='dotplot', enrichment_cutoff=0.05):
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
    enrichr_lib: str or list of str, optional
        Name(s) of the Enrichr libraries to use for enrichment. If None, no enrichment is performed.
    organism: str, optional
        Organism for GSEA. Default is 'Human'.
    top_terms: int, optional
        Number of top enriched terms to display in plots. Default is 5.
    force_download: bool, optional
        Force re-download of Enrichr library. Default is False.
    gsea_plot_type: str, optional
        Type of plot for enrichment results. Only the interactive dotplot style is supported.
    enrichment_cutoff: float, optional
        P-value cutoff for enrichment terms. If no terms pass, the top available terms are shown.

    Returns:
    -------
    fig: plotly.graph_objects.Figure
        The Plotly figure containing the grid of endotype plots.
    enrichment_results: dict, optional
        Dictionary of GSEA results for each endotype (only if enrichr_lib is provided).
    """

    if gsea_plot_type != 'dotplot':
        raise ValueError("plot_endotype_grid now supports the interactive 'dotplot' enrichment style only.")

    num_endotypes = len(endotypes)
    enrichr_libraries = _as_enrichr_libraries(enrichr_lib)
    enrichment_horizontal_spacing = 0.025
    enrichment_vertical_spacing = 0.045 if num_endotypes > ncols else 0.07
    network_horizontal_spacing = 0.035
    network_vertical_spacing = 0.06 if num_endotypes > ncols else 0.08

    # Determine subplot structure based on whether GSEA is enabled
    if enrichr_libraries:
        term_libraries = {
            library_name: download_enrichr_library(
                library_name,
                organism=organism,
                force_download=force_download,
            )
            for library_name in enrichr_libraries
        }

        # Each endotype gets 2 columns (network + enrichment plot)
        total_cols = ncols * 2
        rows = (num_endotypes + ncols - 1) // ncols

        specs = []
        for _ in range(rows):
            row_specs = []
            for _ in range(ncols):
                row_specs.extend([{'type': 'scatter'}, {'type': 'scatter'}])
            specs.append(row_specs)

        # Create subplot titles
        subplot_titles = []
        for name in endotypes.keys():
            subplot_titles.extend([f'Endotype: {name}', 'Enrichment'])

        fig = make_subplots(rows=rows, cols=total_cols,
                            specs=specs,
                            subplot_titles=subplot_titles,
                            horizontal_spacing=enrichment_horizontal_spacing,
                            vertical_spacing=enrichment_vertical_spacing,
                            column_widths=[0.55, 0.45] * ncols)

        enrichment_results = {}
        enrichment_plot_tables = {}
    else:
        cols = ncols
        rows = (num_endotypes + cols - 1) // cols
        fig = make_subplots(rows=rows, cols=cols,
                            subplot_titles=[f'Endotype: {name}' for name in endotypes.keys()],
                            horizontal_spacing=network_horizontal_spacing,
                            vertical_spacing=network_vertical_spacing)
        enrichment_results = None
        enrichment_plot_tables = None

    endotype_colors = sns.color_palette("hsv", n_colors=num_endotypes)
    database_order = []
    color_map = {}
    shown_legends = set()
    if enrichr_libraries:
        database_order = [_format_gene_set_database(library_name) for library_name in enrichr_libraries]
        palette = px.colors.qualitative.Safe + px.colors.qualitative.Set2 + px.colors.qualitative.Pastel
        color_map = {database: palette[i % len(palette)] for i, database in enumerate(database_order)}

    for idx, (endotype_name, endotype_genes) in enumerate(endotypes.items()):
        # Calculate row and column for network plot
        if enrichr_libraries:
            row = idx // ncols + 1
            network_col = (idx % ncols) * 2 + 1
            enrichment_col = network_col + 1
        else:
            row = idx // ncols + 1
            network_col = idx % ncols + 1
        
        # Get subgraph for this endotype
        subgraph = plot_endotype(endotype_genes, G, seed_genes,
                                  path_length=path_length,
                                  endotype_color=endotype_colors[idx],
                                  layout_seed=layout_seed,
                                  return_plot=False)

        if limit_lcc and len(subgraph) > 0 and nx.number_connected_components(subgraph) > 1:
            largest_cc = max(nx.connected_components(subgraph), key=len)
            subgraph = subgraph.subgraph(largest_cc).copy()

        # Calculate layout
        if layout == 'spring':
            pos = nx.spring_layout(subgraph, seed=layout_seed)
        elif layout == 'kk':
            pos = nx.kamada_kawai_layout(subgraph)
        
        # Calculate node sizes
        if node_size == 'betweenness':
            betweenness = nx.betweenness_centrality(subgraph)
            node_sizes = [50*betweenness[node] for node in subgraph.nodes()]
        elif node_size == 'degree':
            degree = dict(subgraph.degree())
            # Normalize degree centrality for better visualization
            max_degree = max(degree.values()) if degree else 1
            degree = {node: d / max_degree for node, d in degree.items()}
            node_sizes = [20 * degree[node] for node in subgraph.nodes()]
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

        # Run enrichment and add interactive multi-source dot plot if requested
        if enrichr_libraries:
            enrichment_table, raw_results = _run_enrichment_for_libraries(
                endotype_genes,
                term_libraries,
                endotype_name=endotype_name,
            )
            enrichment_results[endotype_name] = raw_results
            plot_res = _prepare_interactive_enrichment_data(
                enrichment_table,
                endotype_name,
                top_terms=top_terms,
                cutoff=enrichment_cutoff,
            )
            enrichment_plot_tables[endotype_name] = plot_res

            if not plot_res.empty:
                for database in _gene_set_database_order(plot_res["Database"], preferred=database_order):
                    if database not in color_map:
                        color_map[database] = px.colors.qualitative.Safe[len(color_map) % len(px.colors.qualitative.Safe)]

                    db_res = plot_res.loc[plot_res["Database"] == database]
                    if db_res.empty:
                        continue

                    fig.add_trace(
                        go.Scatter(
                            x=db_res["-log10(p-value)"],
                            y=db_res["Term"],
                            mode="markers",
                            name=database,
                            legendgroup=database,
                            showlegend=database not in shown_legends,
                            marker=dict(
                                color=color_map[database],
                                size=np.clip(db_res["Overlap count"].fillna(1) * 3, 12, 30),
                                opacity=0.85,
                                line=dict(color="black", width=0.5),
                            ),
                            customdata=np.stack(
                                [
                                    db_res["Database"],
                                    db_res["P-value used"],
                                    db_res["Overlap"].fillna("") if "Overlap" in db_res.columns else [""] * len(db_res),
                                    db_res["Gene count"],
                                    db_res["Genes hover"],
                                ],
                                axis=-1,
                            ),
                            hovertemplate=(
                                "<b>%{y}</b><br>"
                                "Database: %{customdata[0]}<br>"
                                "-log10(p): %{x:.2f}<br>"
                                "P-value: %{customdata[1]:.3e}<br>"
                                "Overlap: %{customdata[2]}<br>"
                                "Gene count: %{customdata[3]}<br>"
                                "<br><b>Genes</b><br>%{customdata[4]}"
                                "<extra></extra>"
                            ),
                        ),
                        row=row,
                        col=enrichment_col,
                    )
                    shown_legends.add(database)

                fig.update_xaxes(title_text="-log10(p-value)", row=row, col=enrichment_col)
                fig.update_yaxes(showticklabels=False, title_text="", row=row, col=enrichment_col)

            else:
                fig.add_annotation(
                    text="No enrichment<br>results",
                    x=0.5, y=0.5,
                    showarrow=False,
                    font=dict(size=12),
                    row=row, col=enrichment_col
                )

    # Update overall layout
    if enrichr_libraries:
        fig.update_layout(height=size_height * rows, width=size_width * ncols * 2,
                          title_text="Network of Multiple Endotypes with Enrichment",
                          legend_title_text="Database",
                          hovermode="closest",
                          hoverdistance=40,
                          hoverlabel=dict(align="left"),
                          showlegend=True,
                          margin=dict(l=25, r=25, t=70, b=35))
        fig.show()
        return fig, enrichment_results
    else:
        fig.update_layout(height=size_height * rows, width=size_width * ncols,
                          title_text="Network of Multiple Endotypes",
                          showlegend=False,
                          margin=dict(l=25, r=25, t=70, b=35))
        fig.show()
        return fig