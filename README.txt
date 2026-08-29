3D Dental Preparation Assessment — Prototype V1

1. Install Python 3.10+.
2. Open a terminal in this folder.
3. Run:
   pip install -r requirements.txt
4. Run:
   streamlit run app.py

Supported:
- STL
- OBJ

V1 provides:
- 3D mesh loading
- Interactive 3D visualization
- Basic dimensions
- PCA principal dimensions
- Surface area
- Volume when available
- Mesh quality information

Next development stage:
- dental landmark detection
- calibrated millimeter measurements
- taper/convergence angle calculation
- occlusal/axial reduction measurement
- finish-line detection
- undercut detection
- expert criteria database
- rule-based scoring
- supervisor feedback
- ML classification
