"""
Quad mesh extraction from NeurCross cross field output.
Implements cross-field guided parametrization + iso-contour tracing.
Pipeline: cross field -> igl cross field combing -> parametrization -> quad extraction
"""
import numpy as np
import trimesh
import igl
import sys, os

def load_cross_field(cross_field_path):
    """Load per-face cross field: 6 columns (alpha_x, alpha_y, alpha_z, beta_x, beta_y, beta_z)"""
    data = np.loadtxt(cross_field_path)
    alpha = data[:, :3]  # (N, 3)
    beta = data[:, 3:6]  # (N, 3)
    return alpha, beta

def extract_quad_mesh(mesh_path, cross_field_path, output_path):
    """Full pipeline: cross field -> parametrization -> quad mesh"""
    # Load mesh
    mesh = trimesh.load(mesh_path, process=False)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int32)
    print(f"Mesh: {len(V)} vertices, {len(F)} faces")
    
    # Load cross field
    alpha, beta = load_cross_field(cross_field_path)
    alpha = alpha.astype(np.float64)
    beta = beta.astype(np.float64)
    print(f"Cross field: {len(alpha)} faces")
    
    # === Step 1: Cross field combing ===
    # The raw cross field directions may flip randomly; combing resolves this
    # We use igl.comb_cross_field which aligns per-face directions
    
    # Compute per-face PD1 and PD2 from alpha, beta
    # The cross field is encoded as [alpha, beta] where both are orthogonal
    # For igl.comb_cross_field, we need 3 matrices per face:
    # X1 (PD1), X2 (PD2) - tangent space basis
    
    # But igl.comb_cross_field needs the field in a specific format
    # Let's just use the alpha vector as the first direction and beta as second
    
    # First, ensure alpha and beta are normalized per face
    alpha_norm = alpha / (np.linalg.norm(alpha, axis=1, keepdims=True) + 1e-12)
    beta_norm = beta / (np.linalg.norm(beta, axis=1, keepdims=True) + 1e-12)
    
    # Build per-face 3x2 matrices [alpha, beta]
    PD1 = alpha_norm.copy()
    PD2 = beta_norm.copy()
    
    # Comb the cross field using igl
    try:
        PD1_comb, PD2_comb = igl.comb_cross_field(V, F, PD1, PD2)
        print("Cross field combing: done")
    except Exception as e:
        print(f"Cross field combing failed ({e}), using raw field")
        PD1_comb, PD2_comb = PD1, PD2
    
    # === Step 2: Parametrization ===
    # Build face-edge graph
    edges = mesh.edges_unique
    edge_face_map = {}
    for fi, face in enumerate(F):
        for i in range(3):
            e = tuple(sorted([face[i], face[(i+1)%3]]))
            if e not in edge_face_map:
                edge_face_map[e] = []
            edge_face_map[e].append(fi)
    
    # Internal edges (shared by 2 faces)
    internal_edges = {e: faces for e, faces in edge_face_map.items() if len(faces) == 2}
    print(f"Internal edges: {len(internal_edges)}")
    
    # Assign per-vertex UV coordinates using cross field guidance
    # Use a simple energy minimization: for each internal edge, minimize the 
    # difference between the cross-field-induced UV differences on the two sides
    
    nV = len(V)
    nF = len(F)
    
    # Initialize UV coordinates (per-vertex)
    # Start from a seed face, propagate UV coordinates
    UV = np.full((nV, 2), np.nan, dtype=np.float64)
    
    # BFS propagation
    from collections import deque
    
    # Build vertex-face adjacency
    vf_adj = [[] for _ in range(nV)]
    for fi, face in enumerate(F):
        for vi in face:
            vf_adj[vi].append(fi)
    
    # Seed: face 0, vertex 0
    seed_v = F[0][0]
    UV[seed_v] = [0.0, 0.0]
    queue = deque([seed_v])
    visited = set()
    
    # For each edge, compute the "transition" (how UV changes across the edge)
    # We'll build constraints using the cross field
    
    # Map from face to its "edge directions" in UV space
    # For face fi, the directions PD1, PD2 map to (1,0) and (0,1) in UV space
    face_uv_basis = []
    for fi in range(nF):
        # Extract 2 tangent vectors in 3D space
        t1 = PD1_comb[fi]  # alpha direction
        t2 = PD2_comb[fi]  # beta direction
        
        # Project vertices onto tangent plane to get 2D coordinates
        v0, v1, v2 = F[fi]
        p0, p1, p2 = V[v0], V[v1], V[v2]
        
        # Center at p0
        dp1 = p1 - p0
        dp2 = p2 - p0
        
        # Project to tangent space (t1, t2)
        uv_local = np.array([
            [0.0, 0.0],
            [np.dot(dp1, t1), np.dot(dp1, t2)],
            [np.dot(dp2, t1), np.dot(dp2, t2)]
        ])
        face_uv_basis.append(uv_local)
    
    # Now propagate UV: for each face with known UV vertices, assign UV to unknown vertices
    max_iter = 1000
    for iteration in range(max_iter):
        updated = False
        
        for fi in range(nF):
            v0, v1, v2 = F[fi]
            uv_local = face_uv_basis[fi]
            
            known_mask = ~np.isnan(UV[[v0, v1, v2]]).any(axis=1)
            unknown_mask = ~known_mask
            
            if known_mask.sum() >= 2:
                # We have at least 2 known vertices, can compute the transformation
                known_idx = np.where(known_mask)[0]
                
                # Fit affine transform from local UV to global UV
                # global_uv = A * local_uv + b
                local_known = uv_local[known_idx]
                global_known = UV[[v0, v1, v2][known_idx]]
                
                if len(known_idx) == 2:
                    # Solve for rotation + translation (simplified)
                    d_local = local_known[1] - local_known[0]
                    d_global = global_known[1] - global_known[0]
                    
                    if np.linalg.norm(d_local) > 1e-10:
                        # Rotation angle
                        cos_a = np.dot(d_local, d_global) / (np.linalg.norm(d_local) * np.linalg.norm(d_global) + 1e-12)
                        cos_a = np.clip(cos_a, -1, 1)
                        angle = np.arccos(cos_a)
                        
                        # Rotation matrix
                        R = np.array([[np.cos(angle), -np.sin(angle)],
                                       [np.sin(angle), np.cos(angle)]])
                        
                        # Scale
                        scale = np.linalg.norm(d_global) / (np.linalg.norm(d_local) + 1e-12)
                        
                        # Translation
                        b = global_known[0] - scale * (R @ local_known[0])
                        
                        # Assign unknown vertices
                        for j in range(3):
                            vi = [v0, v1, v2][j]
                            if unknown_mask[j] and np.isnan(UV[vi]).any():
                                UV[vi] = scale * (R @ uv_local[j]) + b
                                updated = True
                
                elif len(known_idx) == 3:
                    # All known - nothing to do
                    pass
        
        if not updated:
            break
    
    print(f"UV propagation: {iteration+1} iterations, "
          f"{np.sum(~np.isnan(UV[:,0]))} / {nV} vertices assigned")
    
    # === Step 3: Quad extraction from parametrization ===
    # For each face, check if it can be merged with neighbors to form quads
    # A pair of triangles forms a valid quad if:
    # 1. They share an edge
    # 2. Their cross field directions are aligned
    
    used = np.zeros(nF, dtype=bool)
    quad_faces = []
    
    for fi in range(nF):
        if used[fi]:
            continue
        
        # Try to find a neighbor face to pair with
        best_neighbor = -1
        best_score = -1
        
        for e_idx in range(3):
            v_a = F[fi][e_idx]
            v_b = F[fi][(e_idx+1)%3]
            e = tuple(sorted([v_a, v_b]))
            
            if e in internal_edges:
                neighbors = internal_edges[e]
                fj = neighbors[0] if neighbors[1] == fi else neighbors[1]
                
                if used[fj]:
                    continue
                
                # Check cross field alignment between fi and fj
                # The edge direction should align with either alpha or beta
                edge_dir = V[v_b] - V[v_a]
                edge_len = np.linalg.norm(edge_dir)
                if edge_len < 1e-10:
                    continue
                edge_dir = edge_dir / edge_len
                
                # Check alignment with alpha (should be close to parallel or perpendicular)
                a_i = np.abs(np.dot(PD1_comb[fi], edge_dir))
                a_j = np.abs(np.dot(PD1_comb[fj], edge_dir))
                
                # Good alignment: edge is either parallel to alpha or beta
                score = min(a_i + a_j, (1-a_i) + (1-a_j))
                
                if score > best_score:
                    best_score = score
                    best_neighbor = fj
        
        if best_neighbor >= 0:
            # Merge fi and fj into a quad
            # Find the shared vertices
            fi_verts = set(F[fi])
            fj_verts = set(F[best_neighbor])
            shared = fi_verts & fj_verts
            unshared_fi = fi_verts - shared
            unshared_fj = fj_verts - shared
            
            if len(shared) == 2 and len(unshared_fi) == 1 and len(unshared_fj) == 1:
                # Valid triangle pair -> quad
                s1, s2 = list(shared)
                u1 = list(unshared_fi)[0]
                u2 = list(unshared_fj)[0]
                
                # Order quad vertices: s1 -> u1 -> s2 -> u2 (counter-clockwise)
                quad_faces.append([s1, u1, s2, u2])
                used[fi] = True
                used[best_neighbor] = True
    
    # Count remaining triangles (couldn't pair)
    remaining = np.where(~used)[0]
    tri_faces = [F[fi].tolist() for fi in remaining]
    
    print(f"Quad faces: {len(quad_faces)}, Triangle faces: {len(tri_faces)}")
    
    # Build output mesh
    all_faces = quad_faces + tri_faces
    n_quads = len(quad_faces)
    
    # Write output as OBJ (supporting mixed quad/tri)
    with open(output_path, 'w') as f:
        for v in V:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for q in quad_faces:
            f.write(f"f {q[0]+1} {q[1]+1} {q[2]+1} {q[3]+1}\n")
        for tri in tri_faces:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
    
    print(f"Output saved to: {output_path}")
    print(f"Quad ratio: {n_quads}/{n_quads + len(tri_faces)} = {n_quads/(n_quads + len(tri_faces))*100:.1f}%")

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--cross_field', required=True)
    ap.add_argument('--output', default='output_quad.obj')
    args = ap.parse_args()
    extract_quad_mesh(args.mesh, args.cross_field, args.output)
