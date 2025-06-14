"""Visualization module for AlphaSecure-Quantum.

This module provides visualization tools for experimental results,
optimization progress, and security analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

# Set style for publication-quality figures
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class PaperFigureGenerator:
    """Generate publication-quality figures for the paper."""
    
    def __init__(self, output_dir: str = "figures"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Configure matplotlib for publication quality
        plt.rcParams.update({
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 11,
            'figure.titlesize': 16,
            'font.family': 'serif',
            'font.serif': ['Times New Roman'],
            'text.usetex': False,  # Set to True if LaTeX is available
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight'
        })
    
    def generate_main_results_figure(self, results_data: Dict[str, Any]) -> str:
        """Generate the main results comparison figure (Figure 1 in paper)."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Extract data
        circuit_names = [r['circuit_name'] for r in results_data['results']]
        original_counts = [r['original_t_count'] for r in results_data['results']]
        optimized_counts = [r['optimized_t_count'] for r in results_data['results']]
        reductions = [r['reduction_percentage'] for r in results_data['results']]
        times = [r['optimization_time'] for r in results_data['results']]
        
        # Subplot 1: T-count comparison (before/after)
        x = np.arange(len(circuit_names))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, original_counts, width, label='Original', 
                       color='#ff7f0e', alpha=0.8)
        bars2 = ax1.bar(x + width/2, optimized_counts, width, label='Optimized', 
                       color='#2ca02c', alpha=0.8)
        
        ax1.set_xlabel('Cryptographic Primitives')
        ax1.set_ylabel('T-gate Count')
        ax1.set_title('T-gate Count: Original vs. Optimized')
        ax1.set_xticks(x)
        ax1.set_xticklabels(circuit_names, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{int(height)}', ha='center', va='bottom', fontsize=9)
        for bar in bars2:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{int(height)}', ha='center', va='bottom', fontsize=9)
        
        # Subplot 2: Reduction percentages
        bars = ax2.bar(circuit_names, reductions, color='#1f77b4', alpha=0.8)
        ax2.set_xlabel('Cryptographic Primitives')
        ax2.set_ylabel('T-count Reduction (%)')
        ax2.set_title('T-count Reduction Achieved')
        ax2.set_xticklabels(circuit_names, rotation=45, ha='right')
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, reduction in zip(bars, reductions):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{reduction:.1f}%', ha='center', va='bottom', fontsize=10)
        
        # Subplot 3: Optimization time analysis
        ax3.scatter(times, reductions, s=100, alpha=0.7, c='#d62728')
        for i, name in enumerate(circuit_names):
            ax3.annotate(name, (times[i], reductions[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        ax3.set_xlabel('Optimization Time (seconds)')
        ax3.set_ylabel('T-count Reduction (%)')
        ax3.set_title('Optimization Efficiency')
        ax3.grid(alpha=0.3)
        
        # Subplot 4: Method comparison
        comparison_data = results_data['comparison_data']
        methods = list(comparison_data.keys())
        avg_reductions = [np.mean(comparison_data[method]) for method in methods]
        
        colors = ['#ff7f0e', '#2ca02c', '#d62728', '#1f77b4']
        bars = ax4.bar(methods, avg_reductions, color=colors, alpha=0.8)
        ax4.set_xlabel('Optimization Methods')
        ax4.set_ylabel('Average T-count Reduction (%)')
        ax4.set_title('Method Comparison')
        ax4.set_xticklabels(methods, rotation=45, ha='right')
        ax4.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, avg_red in zip(bars, avg_reductions):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{avg_red:.1f}%', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        # Save figure
        fig_path = self.output_dir / "main_results_figure.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(fig_path)
    
    def generate_security_analysis_figure(self, security_data: Dict[str, Any]) -> str:
        """Generate security preservation analysis figure."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Extract security data
        circuit_names = list(security_data.keys())
        security_preserved = [security_data[name]['security_preserved'] for name in circuit_names]
        reductions = [security_data[name]['reduction_achieved'] for name in circuit_names]
        
        # Subplot 1: Security preservation status
        colors = ['#2ca02c' if sp else '#d62728' for sp in security_preserved]
        bars = ax1.bar(circuit_names, reductions, color=colors, alpha=0.8)
        
        ax1.set_xlabel('Cryptographic Primitives')
        ax1.set_ylabel('T-count Reduction (%)')
        ax1.set_title('T-count Reduction with Security Status')
        ax1.set_xticklabels(circuit_names, rotation=45, ha='right')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels and security status
        for i, (bar, reduction, secure) in enumerate(zip(bars, reductions, security_preserved)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{reduction:.1f}%', ha='center', va='bottom', fontsize=10)
            status = "✓" if secure else "✗"
            ax1.text(bar.get_x() + bar.get_width()/2., height/2,
                    status, ha='center', va='center', fontsize=16, 
                    color='white', weight='bold')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#2ca02c', alpha=0.8, label='Security Preserved'),
            Patch(facecolor='#d62728', alpha=0.8, label='Security Compromised')
        ]
        ax1.legend(handles=legend_elements)
        
        # Subplot 2: Security properties heatmap
        # Create a matrix of security properties
        properties_matrix = []
        property_names = []
        
        for circuit_name in circuit_names:
            props = security_data[circuit_name]['original_properties']
            if not property_names:  # First iteration
                property_names = list(props.keys())
            properties_matrix.append([1 if props[prop] else 0 for prop in property_names])
        
        im = ax2.imshow(properties_matrix, cmap='RdYlGn', aspect='auto')
        ax2.set_xticks(range(len(property_names)))
        ax2.set_yticks(range(len(circuit_names)))
        ax2.set_xticklabels(property_names, rotation=45, ha='right')
        ax2.set_yticklabels(circuit_names)
        ax2.set_title('Security Properties Matrix')
        
        # Add text annotations
        for i in range(len(circuit_names)):
            for j in range(len(property_names)):
                text = "✓" if properties_matrix[i][j] else "✗"
                ax2.text(j, i, text, ha="center", va="center", 
                        color="white" if properties_matrix[i][j] else "black",
                        fontsize=12, weight='bold')
        
        plt.tight_layout()
        
        # Save figure
        fig_path = self.output_dir / "security_analysis_figure.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(fig_path)
    
    def generate_scalability_figure(self, scalability_data: List[Dict[str, Any]]) -> str:
        """Generate scalability analysis figure."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Extract data
        circuit_sizes = [d['circuit_size'] for d in scalability_data]
        opt_times = [d['optimization_time'] for d in scalability_data]
        reductions = [d['reduction_percentage'] for d in scalability_data]
        iterations = [d['iterations'] for d in scalability_data]
        
        # Subplot 1: Optimization time vs circuit size
        ax1.loglog(circuit_sizes, opt_times, 'o-', linewidth=2, markersize=8, color='#1f77b4')
        ax1.set_xlabel('Circuit Size (gates)')
        ax1.set_ylabel('Optimization Time (seconds)')
        ax1.set_title('Scalability: Optimization Time')
        ax1.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(np.log(circuit_sizes), np.log(opt_times), 1)
        p = np.poly1d(z)
        ax1.plot(circuit_sizes, np.exp(p(np.log(circuit_sizes))), "--", alpha=0.8, color='red')
        
        # Subplot 2: Reduction quality vs circuit size
        ax2.semilogx(circuit_sizes, reductions, 's-', linewidth=2, markersize=8, color='#ff7f0e')
        ax2.set_xlabel('Circuit Size (gates)')
        ax2.set_ylabel('T-count Reduction (%)')
        ax2.set_title('Scalability: Reduction Quality')
        ax2.grid(True, alpha=0.3)
        
        # Subplot 3: Iterations vs circuit size
        ax3.loglog(circuit_sizes, iterations, '^-', linewidth=2, markersize=8, color='#2ca02c')
        ax3.set_xlabel('Circuit Size (gates)')
        ax3.set_ylabel('Optimization Iterations')
        ax3.set_title('Scalability: Convergence')
        ax3.grid(True, alpha=0.3)
        
        # Subplot 4: Efficiency metric (reduction per second)
        efficiency = [r/t for r, t in zip(reductions, opt_times)]
        ax4.semilogx(circuit_sizes, efficiency, 'D-', linewidth=2, markersize=8, color='#d62728')
        ax4.set_xlabel('Circuit Size (gates)')
        ax4.set_ylabel('Efficiency (% reduction/second)')
        ax4.set_title('Optimization Efficiency')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        fig_path = self.output_dir / "scalability_figure.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(fig_path)
    
    def generate_interactive_dashboard(self, all_data: Dict[str, Any]) -> str:
        """Generate interactive dashboard using Plotly."""
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('T-count Reduction by Method', 'Optimization Time Analysis',
                          'Security Preservation', 'Scalability Analysis'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": True}]]
        )
        
        # Data extraction
        results = all_data['benchmark_suite']['results']
        circuit_names = [r['circuit_name'] for r in results]
        reductions = [r['reduction_percentage'] for r in results]
        times = [r['optimization_time'] for r in results]
        
        # Plot 1: Method comparison
        comparison_data = all_data['benchmark_suite']['comparison_data']
        for i, (method, values) in enumerate(comparison_data.items()):
            fig.add_trace(
                go.Bar(name=method, x=circuit_names, y=values, 
                      showlegend=True if i == 0 else False),
                row=1, col=1
            )
        
        # Plot 2: Time vs Reduction scatter
        fig.add_trace(
            go.Scatter(x=times, y=reductions, mode='markers+text',
                      text=circuit_names, textposition="top center",
                      name='Circuits', showlegend=False),
            row=1, col=2
        )
        
        # Plot 3: Security status
        security_colors = ['green' if r['security_preserved'] else 'red' for r in results]
        fig.add_trace(
            go.Bar(x=circuit_names, y=reductions, 
                  marker_color=security_colors, name='Security Status',
                  showlegend=False),
            row=2, col=1
        )
        
        # Plot 4: Scalability (if available)
        if 'scalability_results' in all_data:
            scalability = all_data['scalability_results']
            sizes = [d['circuit_size'] for d in scalability]
            scale_times = [d['optimization_time'] for d in scalability]
            scale_reductions = [d['reduction_percentage'] for d in scalability]
            
            fig.add_trace(
                go.Scatter(x=sizes, y=scale_times, mode='lines+markers',
                          name='Time', line=dict(color='blue'), showlegend=False),
                row=2, col=2
            )
            fig.add_trace(
                go.Scatter(x=sizes, y=scale_reductions, mode='lines+markers',
                          name='Reduction', line=dict(color='red'), showlegend=False),
                row=2, col=2, secondary_y=True
            )
        
        # Update layout
        fig.update_layout(
            title_text="AlphaSecure-Quantum: Interactive Results Dashboard",
            title_x=0.5,
            height=800,
            showlegend=True
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Cryptographic Primitives", row=1, col=1)
        fig.update_xaxes(title_text="Optimization Time (s)", row=1, col=2)
        fig.update_xaxes(title_text="Cryptographic Primitives", row=2, col=1)
        fig.update_xaxes(title_text="Circuit Size (gates)", row=2, col=2, type="log")
        
        fig.update_yaxes(title_text="T-count Reduction (%)", row=1, col=1)
        fig.update_yaxes(title_text="T-count Reduction (%)", row=1, col=2)
        fig.update_yaxes(title_text="T-count Reduction (%)", row=2, col=1)
        fig.update_yaxes(title_text="Optimization Time (s)", row=2, col=2, type="log")
        fig.update_yaxes(title_text="T-count Reduction (%)", row=2, col=2, secondary_y=True)
        
        # Save interactive figure
        html_path = self.output_dir / "interactive_dashboard.html"
        fig.write_html(str(html_path))
        
        return str(html_path)

def create_paper_table(results_data: Dict[str, Any], output_path: str = "paper_table.tex") -> str:
    """Create LaTeX table for the paper."""
    results = results_data['results']
    
    # Create LaTeX table
    latex_table = """\\begin{table}[htbp]
\\centering
\\caption{Experimental Results: T-gate Optimization for Cryptographic Circuits}
\\label{tab:experimental_results}
\\begin{tabular}{lccccc}
\\toprule
\\textbf{Cryptographic Primitive} & \\textbf{Original} & \\textbf{Optimized} & \\textbf{Reduction} & \\textbf{Time} & \\textbf{Security} \\\\
& \\textbf{T-count} & \\textbf{T-count} & \\textbf{(\\%)} & \\textbf{(hours)} & \\textbf{Preserved} \\\\
\\midrule
"""
    
    for result in results:
        security_symbol = "\\checkmark" if result['security_preserved'] else "\\times"
        latex_table += f"{result['circuit_name']} & {result['original_t_count']} & {result['optimized_t_count']} & {result['reduction_percentage']:.1f}\\% & {result['optimization_time']/3600:.1f} & {security_symbol} \\\\\n"
    
    # Calculate averages
    avg_reduction = np.mean([r['reduction_percentage'] for r in results])
    avg_time = np.mean([r['optimization_time'] for r in results]) / 3600
    security_rate = sum(1 for r in results if r['security_preserved']) / len(results) * 100
    
    latex_table += f"""\\midrule
\\textbf{{Average}} & -- & -- & \\textbf{{{avg_reduction:.1f}\\%}} & \\textbf{{{avg_time:.1f}}} & \\textbf{{{security_rate:.0f}\\%}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    
    # Save table
    with open(output_path, 'w') as f:
        f.write(latex_table)
    
    return latex_table

def generate_all_paper_visuals(experiment_results: Dict[str, Any], output_dir: str = "paper_figures"):
    """Generate all visualizations needed for the paper."""
    print("🎨 Generating all paper visualizations...")
    
    # Initialize figure generator
    fig_gen = PaperFigureGenerator(output_dir)
    
    generated_files = []
    
    # Generate main results figure
    if 'benchmark_suite' in experiment_results:
        main_fig = fig_gen.generate_main_results_figure(experiment_results['benchmark_suite'])
        generated_files.append(main_fig)
        print(f"✅ Generated main results figure: {main_fig}")
    
    # Generate security analysis figure
    if 'security_results' in experiment_results:
        security_fig = fig_gen.generate_security_analysis_figure(experiment_results['security_results'])
        generated_files.append(security_fig)
        print(f"✅ Generated security analysis figure: {security_fig}")
    
    # Generate scalability figure
    if 'scalability_results' in experiment_results:
        scalability_fig = fig_gen.generate_scalability_figure(experiment_results['scalability_results'])
        generated_files.append(scalability_fig)
        print(f"✅ Generated scalability figure: {scalability_fig}")
    
    # Generate interactive dashboard
    dashboard = fig_gen.generate_interactive_dashboard(experiment_results)
    generated_files.append(dashboard)
    print(f"✅ Generated interactive dashboard: {dashboard}")
    
    # Generate LaTeX table
    if 'benchmark_suite' in experiment_results:
        table_path = Path(output_dir) / "experimental_results_table.tex"
        latex_table = create_paper_table(experiment_results['benchmark_suite'], str(table_path))
        generated_files.append(str(table_path))
        print(f"✅ Generated LaTeX table: {table_path}")
    
    print(f"\n🎉 All visualizations generated successfully!")
    print(f"📁 Files saved in: {output_dir}")
    print("📋 Generated files:")
    for file_path in generated_files:
        print(f"   - {file_path}")
    
    return generated_files 