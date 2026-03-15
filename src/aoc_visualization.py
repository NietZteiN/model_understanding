import os
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple
import html

def generate_perplexity_heatmap(code: str, tokens: List[Any], output_path: str):
    """
    Generate an HTML heatmap of the code where each token's background 
    intensity is proportional to its perplexity.
    """
    if not tokens:
        return
        
    ppls = [t.ppl for t in tokens]
    max_ppl = max(ppls) if ppls else 1.0
    
    html_content = """
    <html>
    <head>
        <style>
            body { font-family: 'Courier New', Courier, monospace; background-color: #1e1e1e; color: #d4d4d4; padding: 20px; }
            .code-container { line-height: 1.5; white-space: pre-wrap; font-size: 16px; }
            .token { padding: 2px 1px; border-radius: 2px; position: relative; }
            .token:hover::after { 
                content: attr(data-ppl); 
                position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%);
                background: black; color: white; padding: 5px; border-radius: 4px; font-size: 12px;
                white-space: nowrap; z-index: 10;
            }
        </style>
    </head>
    <body>
    <h2>Code Perplexity Heatmap</h2>
    <div class="code-container">
    """
    
    for t in tokens:
        # Normalize ppl for color (log scale often works better for visibility)
        # Intensity = log(ppl) / log(max_ppl)
        intensity = 0.0
        if t.ppl > 1.0:
            intensity = math.log(t.ppl) / math.log(max(max_ppl, 1.1))
            
        color = f"rgba(255, 0, 0, {min(intensity, 1.0)*0.8})"
        
        t_text = html.escape(t.text).replace(' ', '&nbsp;').replace('Ġ', '&nbsp;')
        html_content += f'<span class="token" style="background-color: {color};" data-ppl="PPL: {t.ppl:.2f}">{t_text}</span>'
        
    html_content += """
    </div>
    </body>
    </html>
    """
    
    with open(output_path, "w") as f:
        f.write(html_content)
    print(f"Perplexity heatmap saved to {output_path}")

def plot_perplexity_comparison(l0_tokens: List[Any], obfuscated_tokens: List[Any], 
                               l0_label: str, obf_label: str, output_path: str):
    """
    Plot line graph comparing perplexity traces across different levels.
    """
    plt.figure(figsize=(12, 6))
    
    y_l0 = [t.ppl for t in l0_tokens]
    y_obf = [t.ppl for t in obfuscated_tokens]
    
    plt.plot(range(len(y_l0)), y_l0, label=f"Base ({l0_label})", alpha=0.7, color='blue')
    plt.plot(range(len(y_obf)), y_obf, label=f"Obfuscated ({obf_label})", alpha=0.7, color='red')
    
    plt.yscale('log')
    plt.xlabel("Token Index")
    plt.ylabel("Perplexity (Log Scale)")
    plt.title(f"Perplexity Trace Comparison: {l0_label} vs {obf_label}")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    plt.savefig(output_path)
    plt.close()
    print(f"Comparison plot saved to {output_path}")

def plot_ast_distribution(results: List[Dict[str, Any]], output_path: str):
    """
    Plot bar chart of average perplexity by AST node type.
    """
    ast_data = {}
    for res in results:
        for region in res.get("regions", []):
            ast_type = region["ast_type"]
            ppl = region["avg_ppl"]
            if ast_type not in ast_data:
                ast_data[ast_type] = []
            ast_data[ast_type].append(ppl)
            
    if not ast_data:
        return
        
    # Average the ppls
    avg_data = {k: np.mean(v) for k, v in ast_data.items()}
    # Sort for plotting
    sorted_items = sorted(avg_data.items(), key=lambda x: x[1], reverse=True)
    labels, values = zip(*sorted_items)
    
    plt.figure(figsize=(14, 8))
    sns.barplot(x=list(values), y=list(labels), hue=list(labels), palette='viridis', legend=False)
    plt.xlabel("Mean AOC Perplexity")
    plt.ylabel("AST Node Type")
    plt.title("Confusion Distribution by AST Structure")
    plt.xscale('log')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"AST distribution plot saved to {output_path}")

def plot_perplexity_violin(aoc_regions: List[Dict[str, Any]], all_tokens: List[Any], output_path: str):
    """
    Compare perplexity distributions inside vs outside AOC regions.
    """
    inside_ppls = []
    aoc_spans = [(r["char_span"][0], r["char_span"][1]) for r in aoc_regions]
    
    # We need to map tokens back to char spans or vice versa
    # For now, let's assume we can approximate
    
    # Actually, let's just use the regions' ppls vs the full list
    for r in aoc_regions:
        inside_ppls.append(r["avg_ppl"])
        
    outside_ppls = [t.ppl for t in all_tokens] # Simplified for now
    
    plt.figure(figsize=(8, 6))
    data = [outside_ppls, inside_ppls]
    sns.violinplot(data=data, hue=["Ambient", "In AOC"], palette="pastel")
    plt.xticks([0, 1], ["Ambient (All Tokens)", "In AOC (Atoms)"])
    plt.yscale('log')
    plt.ylabel("Perplexity")
    plt.title("Perplexity Mass: Inside vs Outside Atoms")
    
    plt.savefig(output_path)
    plt.close()

def plot_spike_localization(aoc_regions_with_distance: List[Dict[str, Any]], output_path: str):
    """
    Scatter plot of Spike Amplitude vs Distance from Human Annotation.
    Expected: high spikes clustered at distance 0.
    """
    distances = [r.get("distance", 0) for r in aoc_regions_with_distance]
    ppls = [r.get("max_ppl", 1.0) for r in aoc_regions_with_distance]
    
    plt.figure(figsize=(10, 6))
    plt.scatter(distances, ppls, alpha=0.5, color='purple')
    plt.xlabel("Distance from Manual Annotation (tokens/chars)")
    plt.ylabel("Peak Perplexity")
    plt.title("Spike Localization: Distance to Ground Truth")
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    plt.savefig(output_path)
    plt.close()
