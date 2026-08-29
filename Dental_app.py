
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import trimesh
import tempfile
from pathlib import Path

st.set_page_config(
    page_title="3D Dental Preparation Assessment - Prototype V1",
    page_icon="🦷",
    layout="wide"
)

st.title("🦷 3D Dental Preparation Assessment")
st.caption("Prototype V1 — STL / OBJ upload + 3D visualization + basic geometric measurements")

@st.cache_data(show_spinner=False)
def load_mesh(file_bytes, filename):
    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(file_bytes)
        temp_path = f.name

    try:
        mesh = trimesh.load(temp_path, force="mesh", process=True)
        if isinstance(mesh, trimesh.Scene):
            geometries = list(mesh.geometry.values())
            if not geometries:
                raise ValueError("The file contains no mesh geometry.")
            mesh = trimesh.util.concatenate(geometries)

        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("Unable to interpret the uploaded file as a 3D mesh.")

        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise ValueError("The mesh is empty.")
        return mesh
    finally:
        try:
            Path(temp_path).unlink(missing_ok=True)
        except Exception:
            pass

def mesh_figure(mesh):
    v = mesh.vertices
    f = mesh.faces

    fig = go.Figure(data=[
        go.Mesh3d(
            x=v[:, 0],
            y=v[:, 1],
            z=v[:, 2],
            i=f[:, 0],
            j=f[:, 1],
            k=f[:, 2],
            opacity=1.0,
            flatshading=False,
            hoverinfo="skip"
        )
    ])

    fig.update_layout(
        scene=dict(
            xaxis_title="X (model units)",
            yaxis_title="Y (model units)",
            zaxis_title="Z (model units)",
            aspectmode="data"
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=650
    )
    return fig

def calculate_metrics(mesh):
    bounds = mesh.bounds
    size = mesh.extents

    # PCA orientation gives principal geometric axes.
    vertices = mesh.vertices.astype(float)
    centered = vertices - vertices.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    transformed = centered @ eigvecs
    pca_size = transformed.max(axis=0) - transformed.min(axis=0)

    return {
        "X extent": float(size[0]),
        "Y extent": float(size[1]),
        "Z extent": float(size[2]),
        "Principal dimension 1": float(pca_size[0]),
        "Principal dimension 2": float(pca_size[1]),
        "Principal dimension 3": float(pca_size[2]),
        "Vertices": int(len(mesh.vertices)),
        "Faces": int(len(mesh.faces)),
        "Surface area": float(mesh.area),
        "Volume": float(abs(mesh.volume)) if mesh.is_volume else np.nan,
        "Watertight": bool(mesh.is_watertight),
    }

with st.sidebar:
    st.header("1. Case Information")
    restoration = st.selectbox(
        "Restoration Type",
        [
            "Not specified",
            "Full Metal Crown",
            "PFM Crown",
            "Zirconia Crown",
            "All-Ceramic Crown",
            "Veneer",
            "Inlay",
            "Onlay"
        ]
    )

    st.header("2. Reference Criteria")
    st.info(
        "Prototype V1 uses geometric measurements only. "
        "Dental acceptance ranges will be added after the expert criteria are defined."
    )

    uploaded = st.file_uploader(
        "Upload 3D tooth preparation",
        type=["stl", "obj"],
        help="Supported formats: STL and OBJ"
    )

if uploaded is None:
    st.markdown("""
    ### Prototype workflow

    **Upload STL/OBJ → 3D visualization → geometric measurements → preparation criteria → AI classification**

    The current version establishes the 3D processing foundation. It does **not** yet assign a clinical grade.
    """)
    st.stop()

try:
    mesh = load_mesh(uploaded.getvalue(), uploaded.name)
except Exception as e:
    st.error(f"Could not process the 3D file: {e}")
    st.stop()

metrics = calculate_metrics(mesh)

tab1, tab2, tab3 = st.tabs(["🦷 3D Model", "📐 Measurements", "🤖 Assessment"])

with tab1:
    st.subheader(f"Uploaded Model: {uploaded.name}")
    st.plotly_chart(mesh_figure(mesh), use_container_width=True)

with tab2:
    st.subheader("Basic 3D Geometry")

    c1, c2, c3 = st.columns(3)
    c1.metric("X Dimension", f"{metrics['X extent']:.3f}")
    c2.metric("Y Dimension", f"{metrics['Y extent']:.3f}")
    c3.metric("Z Dimension", f"{metrics['Z extent']:.3f}")

    c4, c5, c6 = st.columns(3)
    c4.metric("Surface Area", f"{metrics['Surface area']:.3f}")
    c5.metric("Vertices", f"{metrics['Vertices']:,}")
    c6.metric("Faces", f"{metrics['Faces']:,}")

    data = pd.DataFrame({
        "Parameter": [
            "X extent",
            "Y extent",
            "Z extent",
            "Principal dimension 1",
            "Principal dimension 2",
            "Principal dimension 3",
            "Surface area",
            "Volume",
            "Watertight"
        ],
        "Value": [
            metrics["X extent"],
            metrics["Y extent"],
            metrics["Z extent"],
            metrics["Principal dimension 1"],
            metrics["Principal dimension 2"],
            metrics["Principal dimension 3"],
            metrics["Surface area"],
            metrics["Volume"],
            metrics["Watertight"]
        ]
    })

    st.dataframe(data, use_container_width=True, hide_index=True)

    st.warning(
        "Important: STL/OBJ files do not inherently guarantee physical units. "
        "The displayed dimensions use the model's coordinate units. "
        "A calibration/reference workflow is required before interpreting them as mm."
    )

with tab3:
    st.subheader("Assessment — Prototype V1")

    st.info(
        f"Selected restoration: **{restoration}**\n\n"
        "Clinical scoring is intentionally disabled in V1 until the expert reference "
        "criteria are entered."
    )

    st.markdown("### Planned evaluation engine")
    st.markdown("""
    1. Detect preparation orientation and anatomical landmarks.
    2. Calculate occlusal and axial reduction.
    3. Calculate convergence/taper angles.
    4. Detect undercuts.
    5. Evaluate finish-line geometry.
    6. Compare each parameter with expert-defined acceptable ranges.
    7. Produce an explainable score.
    8. Store supervisor corrections as training data.
    """)

    st.markdown("### Planned output")
    preview = pd.DataFrame({
        "Criterion": [
            "Occlusal Reduction",
            "Axial Reduction",
            "Taper / Convergence",
            "Finish Line",
            "Undercut",
            "Surface Quality"
        ],
        "Status": ["Pending"] * 6,
        "AI / Rule Score": ["—"] * 6,
        "Supervisor Decision": ["Pending"] * 6
    })
    st.dataframe(preview, use_container_width=True, hide_index=True)

st.divider()
st.caption("Dental Preparation AI — Prototype V1")
