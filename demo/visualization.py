"""
Visualization utilities for molecular docking demo
3D molecular viewers, optimization animations, and interactive plots
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
import base64
import io

try:
    import py3Dmol
    PY3DMOL_AVAILABLE = True
except ImportError:
    PY3DMOL_AVAILABLE = False
    print(" py3Dmol not available - 3D molecular visualization disabled")

def create_3d_molecule_viewer(protein_pdb: str = None, ligand_smiles: str = None, 
                            pose: np.ndarray = None, width: int = 400, height: int = 400) -> str:
    """
    Create 3D molecular viewer using py3Dmol
    
    Args:
        protein_pdb: PDB string or path to PDB file
        ligand_smiles: SMILES string for ligand
        pose: 6D pose vector [x, y, z, rx, ry, rz]
        width: Viewer width
        height: Viewer height
        
    Returns:
        HTML string for 3D viewer
    """
    if not PY3DMOL_AVAILABLE:
        return create_fallback_3d_viewer(pose, width, height)
    
    try:
        # Create py3Dmol viewer
        viewer = py3Dmol.view(width=width, height=height)
        
        # Add protein if provided
        if protein_pdb:
            if protein_pdb.endswith('.pdb'):
                with open(protein_pdb, 'r') as f:
                    pdb_data = f.read()
            else:
                pdb_data = protein_pdb
            
            viewer.addModel(pdb_data, 'pdb')
            viewer.setStyle({'cartoon': {'color': 'spectrum'}})
        
        # Add ligand if provided (simplified representation)
        if ligand_smiles and pose is not None:
            # Create simple sphere representation for ligand
            x, y, z = pose[:3]
            viewer.addSphere({
                'center': {'x': float(x), 'y': float(y), 'z': float(z)},
                'radius': 2.0,
                'color': 'red',
                'alpha': 0.8
            })
        
        viewer.zoomTo()
        viewer.spin(True)
        
        # Return HTML
        return viewer._make_html()
        
    except Exception as e:
        print(f"Error creating 3D viewer: {e}")
        return create_fallback_3d_viewer(pose, width, height)

def create_fallback_3d_viewer(pose: np.ndarray = None, width: int = 400, height: int = 400) -> str:
    """
    Create fallback 3D visualization using Plotly
    """
    if pose is None:
        pose = np.array([0, 0, 0, 0, 0, 0])
    
    # Create simple 3D representation
    fig = go.Figure()
    
    # Add protein representation (simplified as surface)
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    x_protein = 5 * np.outer(np.cos(u), np.sin(v))
    y_protein = 5 * np.outer(np.sin(u), np.sin(v))
    z_protein = 5 * np.outer(np.ones(np.size(u)), np.cos(v))
    
    fig.add_trace(go.Surface(
        x=x_protein, y=y_protein, z=z_protein,
        colorscale='Blues',
        opacity=0.3,
        name='Protein'
    ))
    
    # Add ligand position
    fig.add_trace(go.Scatter3d(
        x=[pose[0]],
        y=[pose[1]],
        z=[pose[2]],
        mode='markers',
        marker=dict(
            size=15,
            color='red',
            symbol='circle'
        ),
        name='Ligand'
    ))
    
    # Add binding site center
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode='markers',
        marker=dict(
            size=10,
            color='gold',
            symbol='diamond'
        ),
        name='Binding Site'
    ))
    
    fig.update_layout(
        title="Molecular Docking Visualization",
        scene=dict(
            xaxis_title="X (Å)",
            yaxis_title="Y (Å)",
            zaxis_title="Z (Å)",
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        width=width,
        height=height,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    
    return fig.to_html(include_plotlyjs=True, div_id="molecule_viewer")

def create_optimization_animation(scores: List[float], poses: List[np.ndarray], 
                                rewards: List[float]) -> go.Figure:
    """
    Create animated plot showing optimization progress
    
    Args:
        scores: List of docking scores over time
        poses: List of 6D poses over time
        rewards: List of rewards over time
        
    Returns:
        Plotly figure with animation
    """
    if not scores:
        # Create dummy data for demo
        steps = np.arange(20)
        scores = np.sin(steps * 0.3) * 0.3 + 0.5 + np.random.normal(0, 0.05, len(steps))
        poses = [np.random.normal(0, 2, 6) for _ in steps]
        rewards = np.random.normal(0.1, 0.3, len(steps))
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Docking Score Evolution', 'Molecule Position (3D)', 
                       'Reward per Step', 'Distance from Binding Site'),
        specs=[[{"secondary_y": False}, {"type": "scene"}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    steps = list(range(len(scores)))
    
    # Score evolution
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=scores,
            mode='lines+markers',
            name='Docking Score',
            line=dict(color='#667eea', width=3),
            marker=dict(size=8)
        ),
        row=1, col=1
    )
    
    # 3D trajectory
    if poses:
        x_coords = [pose[0] for pose in poses]
        y_coords = [pose[1] for pose in poses]
        z_coords = [pose[2] for pose in poses]
        
        fig.add_trace(
            go.Scatter3d(
                x=x_coords,
                y=y_coords,
                z=z_coords,
                mode='lines+markers',
                marker=dict(
                    size=5,
                    color=scores,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Score", x=0.85)
                ),
                line=dict(color='darkblue', width=5),
                name='Trajectory'
            ),
            row=1, col=2
        )
    
    # Rewards
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=rewards,
            mode='lines+markers',
            name='Reward',
            line=dict(color='#ff6b6b', width=2),
            fill='tonexty'
        ),
        row=2, col=1
    )
    
    # Distance from binding site
    if poses:
        distances = [np.linalg.norm(pose[:3]) for pose in poses]
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=distances,
                mode='lines+markers',
                name='Distance',
                line=dict(color='#4ecdc4', width=2)
            ),
            row=2, col=2
        )
    
    # Update layout
    fig.update_layout(
        title="RL Optimization Progress",
        height=600,
        showlegend=True,
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                buttons=list([
                    dict(
                        args=[{"visible": [True, True, True, True]}],
                        label="Play All",
                        method="restyle"
                    ),
                    dict(
                        args=[{"visible": [True, False, False, False]}],
                        label="Score Only",
                        method="restyle"
                    )
                ]),
                pad={"r": 10, "t": 10},
                showactive=True,
                x=0.01,
                xanchor="left",
                y=1.02,
                yanchor="top"
            ),
        ]
    )
    
    return fig

def create_performance_comparison_chart(data: Dict[str, List]) -> go.Figure:
    """
    Create performance comparison chart
    
    Args:
        data: Dictionary with method names and performance metrics
        
    Returns:
        Plotly figure
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Success Rate', 'Speed (Time per Molecule)', 
                       'Memory Usage', 'Overall Score'),
        specs=[[{"type": "bar"}, {"type": "bar"}],
               [{"type": "bar"}, {"type": "bar"}]]
    )
    
    methods = data.get('Method', ['Method 1', 'Method 2', 'Method 3'])
    success_rates = data.get('Success Rate', [0.6, 0.7, 0.8])
    times = data.get('Avg Time (seconds)', [300, 200, 100])
    memory = data.get('Memory Usage (MB)', [512, 768, 256])
    
    # Success rate
    fig.add_trace(
        go.Bar(
            x=methods,
            y=success_rates,
            name='Success Rate',
            marker_color='#667eea'
        ),
        row=1, col=1
    )
    
    # Speed (inverse time for better visualization)
    speed_scores = [300/t for t in times]  # Higher is better
    fig.add_trace(
        go.Bar(
            x=methods,
            y=speed_scores,
            name='Speed Score',
            marker_color='#ff6b6b'
        ),
        row=1, col=2
    )
    
    # Memory efficiency (inverse memory)
    memory_scores = [512/m for m in memory]  # Higher is better
    fig.add_trace(
        go.Bar(
            x=methods,
            y=memory_scores,
            name='Memory Efficiency',
            marker_color='#4ecdc4'
        ),
        row=2, col=1
    )
    
    # Overall score (normalized combination)
    overall_scores = [
        (sr * speed * mem) / max(success_rates) / max(speed_scores) / max(memory_scores)
        for sr, speed, mem in zip(success_rates, speed_scores, memory_scores)
    ]
    fig.add_trace(
        go.Bar(
            x=methods,
            y=overall_scores,
            name='Overall Score',
            marker_color='#45b7d1'
        ),
        row=2, col=2
    )
    
    fig.update_layout(
        height=500,
        showlegend=False,
        title="Performance Comparison Across Methods"
    )
    
    return fig

def create_training_progress_plot(training_stats: Dict[str, List]) -> go.Figure:
    """
    Create training progress visualization
    
    Args:
        training_stats: Dictionary with training statistics
        
    Returns:
        Plotly figure
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Episode Rewards', 'Success Rate', 'Actor Loss', 'Critic Loss')
    )
    
    episodes = list(range(len(training_stats.get('rewards', []))))
    
    # Episode rewards
    rewards = training_stats.get('rewards', [])
    if rewards:
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=rewards,
                mode='lines',
                name='Episode Reward',
                line=dict(color='#667eea')
            ),
            row=1, col=1
        )
    
    # Success rate (rolling average)
    success_data = training_stats.get('success_rates', [])
    if success_data:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(success_data))),
                y=success_data,
                mode='lines',
                name='Success Rate',
                line=dict(color='#4ecdc4')
            ),
            row=1, col=2
        )
    
    # Actor loss
    actor_loss = training_stats.get('actor_loss', [])
    if actor_loss:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(actor_loss))),
                y=actor_loss,
                mode='lines',
                name='Actor Loss',
                line=dict(color='#ff6b6b')
            ),
            row=2, col=1
        )
    
    # Critic loss
    critic_loss = training_stats.get('critic_loss', [])
    if critic_loss:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(critic_loss))),
                y=critic_loss,
                mode='lines',
                name='Critic Loss',
                line=dict(color='#feca57')
            ),
            row=2, col=2
        )
    
    fig.update_layout(
        height=500,
        title="Training Progress",
        showlegend=False
    )
    
    return fig

def create_molecule_property_radar(ligand_smiles: str) -> go.Figure:
    """
    Create radar chart for molecule properties
    
    Args:
        ligand_smiles: SMILES string
        
    Returns:
        Plotly figure
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Crippen
        
        mol = Chem.MolFromSmiles(ligand_smiles)
        if mol is None:
            return create_dummy_radar_chart()
        
        # Calculate molecular properties
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        rotatable = Descriptors.NumRotatableBonds(mol)
        tpsa = Descriptors.TPSA(mol)
        
        # Normalize properties (0-100 scale)
        properties = {
            'Molecular Weight': min(100, (mw / 500) * 100),
            'LogP': min(100, max(0, (logp + 2) / 7 * 100)),
            'H-Bond Donors': min(100, (hbd / 5) * 100),
            'H-Bond Acceptors': min(100, (hba / 10) * 100),
            'Rotatable Bonds': min(100, (rotatable / 10) * 100),
            'Polar Surface Area': min(100, (tpsa / 200) * 100)
        }
        
    except ImportError:
        # Fallback without RDKit
        properties = {
            'Molecular Weight': 60,
            'LogP': 45,
            'H-Bond Donors': 30,
            'H-Bond Acceptors': 40,
            'Rotatable Bonds': 35,
            'Polar Surface Area': 50
        }
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=list(properties.values()),
        theta=list(properties.keys()),
        fill='toself',
        name='Molecule Properties',
        line_color='#667eea'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        showlegend=True,
        title="Molecular Properties",
        height=400
    )
    
    return fig

def create_dummy_radar_chart() -> go.Figure:
    """Create dummy radar chart when RDKit is not available"""
    properties = {
        'Property 1': 60,
        'Property 2': 45,
        'Property 3': 30,
        'Property 4': 40,
        'Property 5': 35,
        'Property 6': 50
    }
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=list(properties.values()),
        theta=list(properties.keys()),
        fill='toself',
        name='Molecule Properties',
        line_color='#667eea'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        showlegend=True,
        title="Molecular Properties (Demo)",
        height=400
    )
    
    return fig

def save_plot_as_image(fig: go.Figure, filename: str, width: int = 800, height: int = 600):
    """
    Save Plotly figure as image
    
    Args:
        fig: Plotly figure
        filename: Output filename
        width: Image width
        height: Image height
    """
    try:
        fig.write_image(filename, width=width, height=height)
        print(f" Plot saved as {filename}")
    except Exception as e:
        print(f" Error saving plot: {e}")

def create_interactive_binding_site(protein_sequence: str, pocket_residues: List[int] = None) -> go.Figure:
    """
    Create interactive binding site visualization
    
    Args:
        protein_sequence: Protein amino acid sequence
        pocket_residues: List of pocket residue indices
        
    Returns:
        Plotly figure
    """
    # Create simplified 2D representation of binding site
    if pocket_residues is None:
        pocket_residues = list(range(10, 20))  # Default pocket
    
    # Generate mock coordinates for residues
    n_residues = len(protein_sequence)
    angles = np.linspace(0, 2*np.pi, n_residues)
    x_coords = 10 * np.cos(angles)
    y_coords = 10 * np.sin(angles)
    
    # Color code residues
    colors = ['lightblue' if i not in pocket_residues else 'red' for i in range(n_residues)]
    
    fig = go.Figure()
    
    # Add all residues
    fig.add_trace(go.Scatter(
        x=x_coords,
        y=y_coords,
        mode='markers+text',
        marker=dict(
            size=8,
            color=colors,
            line=dict(width=1, color='black')
        ),
        text=[f"{protein_sequence[i]}{i}" for i in range(min(n_residues, 50))],  # Limit for performance
        textposition="middle center",
        name='Protein Residues',
        hovertemplate='Residue: %{text}<br>Position: (%{x:.1f}, %{y:.1f})<extra></extra>'
    ))
    
    # Highlight binding site
    if pocket_residues:
        pocket_x = [x_coords[i] for i in pocket_residues if i < len(x_coords)]
        pocket_y = [y_coords[i] for i in pocket_residues if i < len(y_coords)]
        
        fig.add_trace(go.Scatter(
            x=pocket_x,
            y=pocket_y,
            mode='markers',
            marker=dict(
                size=15,
                color='red',
                symbol='circle-open',
                line=dict(width=3, color='darkred')
            ),
            name='Binding Site',
            hovertemplate='Binding Site Residue<extra></extra>'
        ))
    
    fig.update_layout(
        title="Protein Binding Site Visualization",
        xaxis_title="X coordinate",
        yaxis_title="Y coordinate",
        height=500,
        showlegend=True,
        hovermode='closest'
    )
    
    return fig

# Test functions
def test_visualizations():
    """Test all visualization functions"""
    print(" Testing visualization functions...")
    
    # Test data
    scores = [0.1, 0.3, 0.5, 0.7, 0.8, 0.75, 0.9]
    poses = [np.random.normal(0, 2, 6) for _ in range(len(scores))]
    rewards = np.random.normal(0.1, 0.3, len(scores))
    
    # Test optimization animation
    fig1 = create_optimization_animation(scores, poses, rewards)
    print(" Optimization animation created")
    
    # Test performance comparison
    data = {
        'Method': ['AutoDock', 'Glide', 'RL Agent'],
        'Success Rate': [0.65, 0.72, 0.78],
        'Avg Time (seconds)': [300, 180, 45],
        'Memory Usage (MB)': [512, 768, 256]
    }
    fig2 = create_performance_comparison_chart(data)
    print(" Performance comparison created")
    
    # Test training progress
    training_stats = {
        'rewards': [1, 2, 3, 4, 5],
        'success_rates': [0.1, 0.3, 0.5, 0.7, 0.8],
        'actor_loss': [1.0, 0.8, 0.6, 0.4, 0.2],
        'critic_loss': [2.0, 1.5, 1.0, 0.7, 0.5]
    }
    fig3 = create_training_progress_plot(training_stats)
    print(" Training progress plot created")
    
    # Test molecule radar
    fig4 = create_molecule_property_radar("CCO")  # Ethanol
    print(" Molecule property radar created")
    
    print(" All visualization tests passed!")

if __name__ == "__main__":
    test_visualizations()